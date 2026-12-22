# Your robot's motors: how long can it keep going?

The effort limits in a robot file say what a joint can do once. What it can do for a shift is
decided by the heat its motor sheds: copper loss grows with the square of the torque, and a winding
that gets too hot trips the drive or loses its insulation. In November 2026 a study of walking
policies on a Unitree Go2 reported a learned baseline that shut down from heat after 19 minutes at
1 m/s with a 5 kg payload, long before its battery was empty ([Ségas et al.,
2026](https://arxiv.org/abs/2611.22231)).

FormaMech takes a run your project already has, repeats it, and follows the winding temperature of
every motor: which one passes its limit first and when, and the shortest rest that makes the run
sustainable. Three capabilities do it, on the Robotics page (**Controllers → Your robot**, steps 20
to 22), the CLI, the MCP server and the SDK.

| Capability | What it does |
|---|---|
| `robotics.motor_heat` | Repeats a run and gives `PASS`, `FAIL` or `REFUSED`, the motor that gives up first and when, the temperature each one settles at, the torque each can hold for ever, and the rest each cycle needs. About a second. |
| `robotics.simulate_motor_temperature_log` | Writes the log a warm-up of the robot would give, with motors whose values are known. To try the fit before any hardware time. |
| `robotics.identify_motor_thermal` | Fits each motor's thermal values to a warm-up log and keeps them in `robots/<name>.motors.json`, where the heat check uses them. |

```bash
formamech agent invoke robotics.import_robot --workspace ./study --args-json '{"builtin": "demo_arm_6dof"}'
formamech agent invoke control.robot_mpc_track --workspace ./study \
  --args-json '{"start_joint_positions": [-60, 45, -100, 0, -35, 0], "target_joint_positions": [60, 45, -100, 0, -35, 0],
                "payload_range_kg": [0, 4], "true_payload_kg": 4, "assumed_payload_kg": 0, "floor_z_mm": 150}'
formamech agent invoke robotics.motor_heat --workspace ./study --args-json '{"example_motors": true}'
```

With the made-up example motors, the demo arm that swings a 4 kg payload there and back without a
break heats its shoulder pan motor to 110 °C (its limit less a margin of 10 K) after 15 minutes,
and a rest of 1.9 s in each 2 s cycle would keep every motor below that for as long as you like.
The verdict stays `REFUSED`, because the motors are invented: give yours (`motors`) for a `PASS` or
a `FAIL`.

## Which run is repeated

`control.robot_mpc_track`, `control.humanoid_stand` and `control.humanoid_walk` leave the joint
angles and torques of their last run in `robots/<name>.run.csv`, and the heat check takes that file
unless you name another (`log_path`). A log of the real robot works too, in the format of
[the drive fit](joint-drive-identification.md#planning-the-run): `time_s`,
`q_<joint>_<rad|deg|m|mm>` and `tau_<joint>_<nm|n>`.

- A run that ends where it started is repeated; any other is played there and back (`playback`).
- A walk repeats one steady stride, not its first and last step (`whole_run` takes all of it).
- `from_s` and `to_s` cut out a part.
- `rest_s` adds a rest to each cycle. By default brakes hold the joints or the robot is parked, and
  the motors only cool; with `rest_holds_pose` they keep the torque the run ends with.
- Joints that were held fixed during the run have no torque in it. They are listed and not judged.

## The motor model

Each motor is two bodies that store heat, the form motor datasheets use:

- The **winding** takes the copper loss `k τ² (1 + 0.0039 (T − 25 °C))`, where `τ` is the drive
  torque at the joint and `k = R / (N K_t)²` follows from the winding resistance `R`, the torque
  constant `K_t` and the gear ratio `N`. Copper's resistance rises with temperature, so a motor
  that is loaded hard enough never settles; the check reports that as such.
- The **housing**, with the gearbox, takes the joint's friction loss. The friction comes from the
  drives you fitted ([your robot's drives](joint-drive-identification.md)), or from the robot file.
- Heat flows from the winding to the housing and on to the air through two thermal resistances.

A cycle of the run is one exact linear map of the temperatures at its start, so thousands of
repeats cost no more than one, and no time step has to be chosen.

A log says in its first line which friction its torque already holds. A measured drive torque holds
all of it, and so does the torque of FormaMech's own runs, in which the damping and the Coulomb
friction of the robot file both act. For a log from another simulation that leaves out Coulomb
friction, or all of it, say so with `friction_in_torque`: the check then adds the missing part to
the motor's torque and to its heat. If you fitted drives without writing them into the robot file,
the check warns that the run's torques do not hold their friction.

## The motors' values

Give them once, in `motors`; joints with the same motor share an entry, and an entry without
`joints` is for all the others:

```bash
formamech agent invoke robotics.motor_heat --workspace ./study --args-json '{
  "duration_min": 30,
  "motors": [
    {"joints": ["shoulder_pan", "shoulder_lift"],
     "winding_resistance_ohm": 0.42, "torque_constant_nm_per_a": 0.13, "gear_ratio": 101,
     "winding_housing_k_per_w": 0.6, "housing_ambient_k_per_w": 0.9,
     "winding_time_constant_s": 40, "housing_time_constant_s": 1500, "max_winding_c": 120},
    {"winding_resistance_ohm": 0.8, "torque_constant_nm_per_a": 0.1, "gear_ratio": 101,
     "winding_housing_k_per_w": 0.9, "housing_ambient_k_per_w": 1.6,
     "winding_time_constant_s": 25, "housing_time_constant_s": 1200}]}'
```

- **Winding resistance** at 25 °C, for the current the torque constant is given in: the terminal
  resistance of a DC motor, or 1.5 times the phase-to-phase resistance when the torque constant is
  per ampere RMS of a three-phase motor. `copper_loss_w_per_nm2` can be given instead of the three.
- **Thermal resistances and time constants** are in the datasheet of most frameless and servo
  motors. They hold on the maker's test flange; built into your robot the motor cools better or
  worse, so measure it (below) when the margin is small.
- **Highest winding temperature** is 120 °C unless you say otherwise. Many drives shut down earlier.

## Measuring them on your robot

Let the robot repeat a motion until it is warm, with a pause now and then, then let it cool down,
and log at 5 Hz or faster for ten minutes or more:

- the joint log above (`time_s`, `q_…`, `tau_…`);
- `winding_<joint>_c`, the winding temperature most drives report, or `housing_<joint>_c` from a
  sensor on the case, or both;
- `ambient_c`, the air (or give it as a number).

`robotics.identify_motor_thermal` fits the four thermal values by least squares on their
logarithms, with the copper loss from the datasheet and the fitted friction as the heat. The pauses
tell the winding apart from the housing. A log with only the housing's temperature cannot see the
winding, so its two values then come from the datasheet.

| Verdict | When |
|---|---|
| `IDENTIFIED` | The log fixes every value within 20 %, and the model predicts held-out fifths of the log about as well as it fits the rest. The values and their spread are kept in the motors file. |
| `AMBIGUOUS` | The log is too short, has no pauses, is sampled too slowly for the motion, or something the model leaves out changes during it. The reason says what to log instead. Nothing is kept. |
| `REFUSED` | The motor warms by less than 8 K, or its temperature or copper loss is missing. |

The spread combines the least-squares covariance (inflated for correlated residuals), how far the
values move when every other sample is left out, and 3 % of the heat itself. The heat check carries
it on as a 90 % band; when the limit lies inside that band the verdict is `REFUSED`, not `PASS`. A
second log (`validation_log_path`) shows the misfit on a run the fit has not seen.

`robotics.simulate_motor_temperature_log` tries all of this without hardware. On a one-hour warm-up
of the demo arm's run above (40 minutes of work with pauses, then cooling, 10 Hz, 0.3 K of sensor
noise) the fit finds the values of the three large joints within 2 %, those of one wrist within
7 %, and says of the other two that the log cannot fix them: one is sampled too slowly, the other
hardly warms. Values fitted to a simulated log are never kept as your robot's motors.

## Scope

A model estimate, not a validation, and no replacement for the drive's own temperature limit. Not
modelled: heat passed from one joint to the next through the links, iron losses, gear losses that
grow with load, magnets that weaken when hot, and air flow that changes with the motion. The Go2
study above needed a network that couples all the robot's motors to come within 1 °C; a compact
robot with motors close together will run warmer than this check says. A fit to a log absorbs part
of these effects for motions like the logged one.

FormaMech has been checked here against its own simulated logs and exact solutions of the model
only. No measured motor log has been used, so nothing on this page is experimental validation. The
two-body model itself is common for robot motors; for one use on a humanoid, with its values
updated while the robot runs, see [Kawaharazuka et al., 2020](https://arxiv.org/abs/2407.08055).
