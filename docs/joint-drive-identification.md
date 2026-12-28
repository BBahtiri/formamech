# Your robot's drives: friction, rotor inertia and gearbox stiffness from a log

A URDF or MJCF file holds rigid joints with a damping, an armature and a friction loss at best,
and often none of them. The real drives behind those joints add a friction that is higher at rest
than in motion, the inertia of a motor turning fast behind its gearbox, and a gearbox that winds up
under torque: a harmonic drive is soft near zero torque and stiffens in two steps, and some
gearboxes have free play. Those are most of the gap between a simulated arm and the real one.

FormaMech fits them to one logged run of your robot and writes them back into the project robot,
so the pose check, MPC and the URDF, MJCF and USD exports use them. Three capabilities do it, on
the Robotics page (**Controllers → Your robot**, steps 3 to 5), the CLI, the MCP server and the SDK.

| Capability | What it does |
|---|---|
| `robotics.design_joint_excitation` | Plans the run: a periodic multi-sine per joint inside the joint and speed limits, written as `robots/<name>.excitation.csv` for the robot's own position controller. |
| `robotics.simulate_joint_log` | Runs that plan on the robot with drives whose values are known, and writes the log a real run would give, with sensor noise. To try the fit before any hardware time. About 40 s for the demo arm; a background job. |
| `robotics.identify_joint_drives` | Fits each joint's drive to a log, gives a verdict per joint, saves `robots/<name>.drives.json` and writes the identified joints into the robot. |

```bash
formamech agent invoke robotics.import_robot --workspace ./study --args-json '{"builtin": "demo_arm_6dof"}'
formamech agent invoke robotics.design_joint_excitation --workspace ./study --args-json '{"unload_joints": ["shoulder_lift"]}'
formamech agent invoke robotics.simulate_joint_log --workspace ./study --args-json '{"harmonic_drive_joints": ["shoulder_lift"]}'
formamech agent invoke robotics.identify_joint_drives --workspace ./study
```

## The drive model

Each joint's drive (`piginot.robotics.drivetrain.JointDrive`) is, in joint-side SI units (rad and
N m, or m and N for a slider):

- **Friction**, LuGre: `F = s0 z + s1 dz/dt + s2 v` with `dz/dt = v - s0 |v| z / g(v)` and
  `g(v) = Fc + (Fs - Fc) exp(-(v / vs)^2)`. At steady speed it is the Stribeck curve plus viscous
  friction `s2 v`; near a reversal the bristles `z` give the small elastic presliding motion.
- **Rotor inertia** on the joint side (the motor's inertia times the gear ratio squared). With the
  gear ratio given, the motor-side value is reported too.
- **Transmission** (`JointCompliance`), only where the motor side is measured: a linear spring (a
  series-elastic actuator), a two-stage spring, or the three-stage harmonic drive of the catalogues
  (`k1, k2, k3` changing at the torques `T1, T2`). Each may have free play (`backlash_rad`, the
  total dead band) and hysteresis (a Dahl element of height `hysteresis_nm`), and a damping.

A joint without a transmission is rigid: its drive torque goes straight to the link, less the
friction. With a transmission, the motor and the link are two bodies joined by the spring.
`simulate_drives` steps the link side with the robot's rigid-body dynamics (without armature,
damping or friction, which the drives hold) and resolves the springs and bristles in sub-steps.

## Planning the run

`robotics.design_joint_excitation` gives each joint a sum of sines with Schroeder phases (so its
peak stays low) on harmonics of one period, shifted by one per joint, so no two joints share a
frequency and the fit can tell them apart. Amplitudes stay inside the joint limits and the peak
speed below a share of each speed limit (`max_velocity_fraction`, 0.5 by default). The run fades in
and out over a second, starting and ending at rest.

A gearbox shows its soft range and its free play only where its torque crosses zero. A joint that
holds the arm against gravity never does: its torque stays on one side. Name such joints in
`unload_joints` and they are centred where gravity hardly loads them (for the demo arm's shoulder,
the arm pointing up); the result lists, for each joint, the gravity torque range over the run and
whether it crosses zero.

The CSV holds `time_s` and `q_ref_<joint>_rad` (or `_m`) at the sample rate. Run it with the
robot's own position controller, clear of its surroundings (the plan checks limits, not
collisions), and log:

- `time_s`, evenly spaced (within 5 %), at 100 Hz or faster and for at least 3 s;
- `q_<joint>_<rad|deg|m|mm>`, the link-side position;
- `tau_<joint>_<nm|n>`, the drive torque: motor current times torque constant times gear ratio,
  or a joint torque sensor;
- `motor_<joint>_<rad|deg|m|mm>`, for each joint whose gearbox stiffness you want: the motor
  encoder divided by the gear ratio.

## Trying it without hardware

`robotics.simulate_joint_log` runs the planned trajectory on the robot with known drives: a
`formamech.joint-drives-v1` file (one the fit wrote, or your datasheet values in that format), or
made-up example drives with a harmonic drive on the joints in `harmonic_drive_joints`. The example
drives are not any real drive's values; they keep the robot file's armature, damping and friction
where it has them and otherwise take friction from 1 % of the effort limit and a harmonic drive
whose stiffness scales with it. A controller like the robot's own (gravity and inertia
feed-forward along the path, PID on the motor side, gains capped so a torque held over one sample
stays stable) tracks the plan. The log gets encoder and torque noise (`encoder_noise_rad`,
`motor_encoder_noise_rad`, `torque_noise_nm`, seeded). The true drives are written beside it, and
a fit of that log is set against them.

A run that would not finish within the call's time limit is stopped with
`BUDGET_OR_RESOURCE_LIMIT` and the advice to plan a shorter run or move fewer joints at a time
(`free_joints`).

## The fit

`robotics.identify_joint_drives` smooths every signal with the same zero-phase Savitzky-Golay
filter (`smoothing_s`, 40 ms by default) and differentiates it, and takes the torque the links
need from the robot's rigid-body model. What is left is the drive's: per joint,
`tau - tau_link = J a + s2 v + friction(v)`, with `a` and `v` on the motor side where a motor
encoder is logged.

- **Friction.** Viscous plus Coulomb, and Stribeck over a grid of Stribeck speeds, fitted by least
  squares on the samples where the joint slides. The bristle stiffness is fitted from the
  presliding near reversals when the log resolves it, and otherwise assumed (`resolved: false`).
- **Transmission.** Twelve structures (one, two or three stiffness ranges, each with or without
  free play and hysteresis); free play, knees and hysteresis width are set by a coarse grid and
  then refined, the stiffnesses, damping and hysteresis height by least squares against the
  link torque.

Every candidate is compared on held-out fifths of the log (contiguous, so a fit cannot interpolate
its neighbours), and the simplest one that predicts within 2 % of the best is chosen. A transmission
model is not chosen when the log cannot speak for it, when fewer than 5 % of the samples load one of
its stiffness ranges or, with free play, when its torque hardly changes sign, nor when it is not
physical (a stiffness, damping or hysteresis below zero). When such a model would have predicted
better, the joint is **AMBIGUOUS**, with the reason and what to log instead.

The spread of each value combines the least-squares covariance (inflated for correlated
residuals), how far the value moves when the smoothing window is halved, and, for the rotor
inertia, a 1 % error in the inertia the links put on the joint (`link_inertia_uncertainty`): an
error in the robot's masses moves the rotor inertia one for one, and for a small rotor behind a
heavy arm it is what limits it.

## Verdicts and what is written

| Verdict | When | What is written |
|---|---|---|
| `IDENTIFIED` | The rotor inertia, Coulomb friction and every stiffness are fixed by the log within 20 %, the viscous friction within 20 % of the friction at the run's peak speed, and the chosen models predict held-out parts of the log about as well as they fit. | The drive, in `robots/<name>.drives.json`, and its rotor inertia (armature), viscous friction (damping) and Coulomb friction (friction loss) in the robot file. |
| `AMBIGUOUS` | The log does not fix a value, or a better model needs data the log lacks. | The drive in the report only. |
| `REFUSED` | The joint barely moves or reverses fewer than four times, or the fit is not physical (often a wrong torque sign or unit, or wrong masses in the robot file). | Nothing. |

Writing into the robot changes its `model_sha256`; the result gives the old and new hash.
`apply_to_robot: false` leaves the robot as it was. Stribeck friction and the transmission stay in
the drives file: the robot's rigid joints cannot hold them, and `export.robot_model` says so in its
notes for each joint that has them.

What was written acts from then on in the pose check, the MPC run and its safety filter, and the
humanoid stand and walk (see [Joint friction](bring-your-own-robot.md#joint-friction)).

On the demo arm, with the example drives and a harmonic drive on the shoulder, the fit of the
Workbench's default run (two periods of 8 s) recovers the Coulomb friction within about 2 % on
every joint and the viscous friction within 1.2 % on four of them, 8 % on the elbow and 20 % on the
shoulder, whose stated spread covers the true value. Of the harmonic drive it finds the two
stiffness ranges the run loads (within 0.6 %) and the knee torque between them (within 0.5 %), and
does not invent the third. The rotor inertias come out within 8 % on the wrists and 24 % on the
base joint, again within two spreads, and the elbow is `AMBIGUOUS`: its rotor inertia is 3 % of
the inertia the links put on it, so a 1 % error in the arm's masses would move it by almost half.

## What the drives are used for next

The pose check, MPC and the exports read the rotor inertia and friction from the robot file.
`robotics.motor_heat` reads the drives file: the friction loss heats each motor's housing, next to
the copper loss of the run's torques. See [Your robot's motors](motor-heat.md).
`robotics.run_band` reads how well the log fixed each value, and says how far the real robot may still be
off from a planned run ([How far the real robot may be off](bring-your-own-robot.md#how-far-the-real-robot-may-be-off)).

## Scope

A calibration on one logged run, not a validation: the drive values reproduce that run within the
misfit shown. How well they predict another motion is shown only by a second log
(`validation_log_path`), whose misfit, for friction and for the transmission, is in the report. A
simulated log tests the fit against a known answer and says nothing about the real robot. The link
torque comes from the robot's rigid-body model, so wrong masses in the robot file show up as wrong
drive values.
