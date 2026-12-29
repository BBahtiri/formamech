# End-to-end tests with real data

Five runs take a real part or robot from its file to the passport, through the same capabilities
that the CLI, MCP and the Workbench call. Each run holds its numbers against limits that were fixed
before the first run. A limit that a run misses is listed here with its numbers, and was not
widened.

```bash
pip install -e ".[fem,ml,cad-gpl,cad-skin,sim-mujoco,scale,realtime]" mcap mcap-ros2-support h5py openpyxl
python -m scripts.e2e                        # every run on the real data
python -m scripts.e2e stress --small         # one run on a small stand-in, in minutes
pytest tests/e2e                             # the stand-ins and the limits of the result files
```

The data is downloaded on demand into the gitignored `.formamech-runs/datasets/e2e/` and checked
against the SHA-256 in `scripts/e2e/data.lock.json`. No raw file is part of the repository. A C99
compiler (gcc or clang) is needed for the walking robot's C code. Together the runs take a few
hours on four cores.

## The five runs

| Run | Real start | Result file |
|---|---|---|
| [CAD part](#cad-part) | The SO-101 mounting plate as STEP | [`e2e_cad_part_check.json`](assets/validation/e2e_cad_part_check.json) |
| [Stress against tests](#stress-against-tests) | Notched steel specimens and a tested steel beam | [`e2e_stress_check.json`](assets/validation/e2e_stress_check.json) |
| [Fatigue life and breaking load](#fatigue-life-and-breaking-load) | Fatigue tests of bars and lugs, notched mortar beams | [`e2e_fatigue_check.json`](assets/validation/e2e_fatigue_check.json) |
| [Robot arm](#robot-arm) | SO-101 with eight recorded motions, a UR5 recording | [`e2e_robot_arm_check.json`](assets/validation/e2e_robot_arm_check.json) |
| [Walking robot](#walking-robot) | Unitree G1 with 277 s of real walking | [`e2e_walking_robot_check.json`](assets/validation/e2e_walking_robot_check.json) |

## CAD part

The mounting plate of the SO-101 arm is held at its four screw holes and pressed on its raised seat
with 0.15 MPa. The run uses the size limit that the Workbench and the command line give you,
150,000 unknowns.

| Step | What came out |
|---|---|
| Check the part as drawn | `UNPROVEN`: four inner corners are too sharp to vouch for |
| Round the corners, once | The supports and loads stay, and no corner is too sharp. `UNPROVEN`, safety factor 6.4 |
| Make it lighter | A version of 8.3 g instead of 11.3 g passes on its own mesh, safety factor 3.5 |
| Check the lighter part | **`UNPROVEN`**, not `PASS` |
| Reshape the part | Refused: it is already the lightest that these faces can make for its loads |
| Credibility table and passport | Written |

**On this part the check does not come to a `PASS` with the default limit.** The peak stress has to
be followed onto a finer mesh, and that mesh is larger than the limit allows. The safety factors
above are those of one mesh, and the result says so. Raising the limit is no way out here. In a
trial with 400,000 unknowns the part needed a second rounding, and the check after it needed
6.2 GB of memory and lightening 4.9 GB. That is over the 4 GB that one call may use, so both calls
were refused after 10 and 34 minutes.

## Stress against tests

A flat steel bar with a V notch of 0.5 mm root radius on both sides has a published stress
concentration factor of 3.1 (Braun et al.). The part check follows the peak onto finer meshes and
it holds. The largest principal stress at the root is 3.01 times the nominal stress, 3% below the
published value. The check itself reports von Mises stress, which is 2.80 times the nominal stress
there.

The tested beam is the SUM4Re steel beam. From four strain readings the total load is found within
3.4% in the median when the supports and jacks are stated, and the credibility table counts the
test. The run uses a third of the calibration readings of the [full
study](identify-from-sensors-and-words.md). With that few, 3 of 12 identified moments named the
wrong jacks, and the calibration and each answer on it warn that the calibration is short. The full
study, with all the readings, names the wrong jacks in 1 of 45. The check of the whole beam takes
more than 30 minutes.

## Fatigue life and breaking load

| Test | Measured, median | FormaMech | Within the limit |
|---|---|---|---|
| Smooth 6061-T6 bar, 180 MPa | 1,500,000 cycles | 2,970,000 | yes, 2 times too long |
| Smooth 6061-T6 bar, 192 MPa | 711,000 | 1,080,000 | yes |
| Smooth 6061-T6 bar, 204 MPa | 552,000 | 405,000 | yes |
| Smooth 6061-T6 bar, 216 MPa | 426,000 | 156,000 | yes |
| Notched S380 bar, 250 MPa | 894,000 | 409,000 | yes |
| Notched S380 bar, 312.5 MPa | 284,000 | 202,000 | yes |
| 7075-T651 lug, 12 kN | 73,900 | at least 6,700 | **no**, 11 times too short |
| 7075-T651 lug, 20 kN | 18,300 | at least 1,450 | **no**, 13 times too short |
| Notched mortar beam, breaking load | 1,605 N | 1,727 N | yes, limit 20% |

The limit for a life is a factor of 3. The lugs err on the safe side and still miss it. A pin goes
through each lug, so the force is stated as a [pin load](design-brief-and-part-check.md#a-pin-or-bolt-in-a-hole)
and the hole is counted by how a crack of 0.127 mm grows, not by the S-N curve. That is a lower
bound: it counts no cycles for the crack to start, and takes the upper bound of the growth rates of
BS 7910. Nothing in it is fitted to these tests. With the force spread evenly over the pressed half
and the S-N curve, the same lugs came out at 760 cycles and none.

The curve for 6061-T6 is estimated from the tensile strength and is the median of polished
specimens. The result names that source and warns that the curve is an estimate. At 180 MPa it
promises twice the measured median.

On the default mesh the mortar beam breaks at 2,020 N, 26% above the tests, and the result warns
that the load can come out too high.

## Robot arm

The SO-101 arm carries its own mounting plate on the gripper.

- It moves with the plate's stress followed, and the plate stays below its limit.
- Eight motions recorded on a real SO-101 add to the plate's record. The plate stays far below its
  limit in each.
- **The recorded motions do not lie inside the stated band.** For each motion the band says where a
  real robot should stay with a chance of 90% over the whole run, and none of the seven motions
  with a band stays inside. While the arm holds against gravity, the shoulder pan is wholly
  outside: up to 0.6 degrees off its command where the band is 0.2 degrees wide. In the chirp it
  is 15 degrees off where the band is 5 degrees wide. The band covers friction, masses, payload
  and servo stiffness, not play or a calibration offset, and the result says so. These recordings
  carry no signed torques, so the check of a log against the band, which would name the cause,
  could not run.
- The band of the light wrist joints says little: it is up to 171 degrees wide. The robot file
  gives every joint an effort limit of 10 N m, so the assumed friction, up to 10% of it, can hold
  a wrist still, and FormaMech warns about that.
- On the 131 s `large_amplitude` motion no band is given: the simulated robots differ so much
  that the band of one wrist joint would be wider than the joint can move.
- Drive identification refuses the 50 Hz recordings and names the rate that it needs.
- The evidence package shows the results of the checks it rests on.

On the UR5 recording the base joint is identified, and it predicts a second stretch of the log
within 17% of its torque. A joint that barely moves is refused, and the joints whose fit is not
physical are marked and not written to the robot.

The robot file of the SO-101 gives every joint the same effort limit of 10 N m and speed limit of
10 rad/s. The working limits follow from these numbers, so they are higher than the real servos
allow.

## Walking robot

The Unitree G1 carries the SO-101 mounting plate as a sensor mount on its chest, with 0.5 kg on it.

- It walks four steps and the plate stays below its limit.
- The C controller gives the torques of the simulation: replayed over 2,850 steps, the largest
  difference is 0.000004 N m.
- In eight walks that all differ, with pushes, no robot falls and six arrive. The plate lasts.
- From 277 s of the real robot's joints and pelvis IMU, the plate peaks at 8.3 MPa of 276 MPa.

The life used by that recording comes back as **unsure**, with a range that reaches 99% of the
plate's life. Footfalls reach 5 g and the log has 500 readings a second, so a shock between two
readings could be missing. The result asks for 21,000 readings a second, which no engineer will
log, so the answer is honest but of little use.

## Data and licences

| Data | Licence |
|---|---|
| [SO-101 robot arm and its printed parts](https://github.com/TheRobotStudio/SO-ARM100), TheRobotStudio | Apache-2.0 |
| [Recorded SO-101 motions](https://github.com/isaac-sim2real/sage), SAGE | Apache-2.0 |
| UR5 description of ROS-Industrial, as shipped in [example-robot-data](https://github.com/Gepetto/example-robot-data) | BSD-3-Clause |
| [UR5 recordings](https://doi.org/10.5281/zenodo.24983460), Sanwal Ahmad Zafar and Wei Qin | CC-BY-4.0 |
| [Unitree G1 walking recordings and model](https://doi.org/10.5281/zenodo.17529720), Qiayuan Liao, BeyondMimic | CC-BY-4.0 |
| [Fatigue tests of 6061-T6](https://doi.org/10.5281/zenodo.24818850), Peng Liu and Jingli Zhou | CC-BY-4.0 |
| [Notched steel specimens](https://doi.org/10.5281/zenodo.6020696), M. Braun, C. Fischer, J. Baumgartner, M. Hecht and I. Varfolomeev | CC-BY-4.0 |
| [Aluminium lugs](https://doi.org/10.5281/zenodo.24139404), Goksel Saracoglu | CC-BY-4.0 |
| [SUM4Re steel beam](https://doi.org/10.5281/zenodo.22686007), J. C. Jiménez Fernández and M. Ezquerro | CC-BY-4.0 |
| [Notched mortar beams](https://doi.org/10.5281/zenodo.3233491), M. Poncelet, CARPIUC | CC-BY-4.0 |

The torque of the UR5 is its motor current times the torque constants of Raviola et al.,
*Robotics* 10(3), 83 (2021), and the gear ratio of 101.
