# Did the contact slip or jam?

A robot test leaves a log of the force at one contact: a wrist sensor during an insertion, a sensor
in one finger of a gripper, or the contact force that MuJoCo, Newton or ROS 2 wrote. Plotted, it
shows a peak. `robotics.contact_log_check` (module `piginot.robotics.contact_log`) says what
happened: when the contact slipped, how hard it would have to be pressed, and when the tool got
stuck. No solver runs, and nothing is trained.

It is on the Robotics page (**Controllers → Check a contact log**, step 2, after the import), in
the CLI, the MCP server and the SDK. In a project with a robot the log counts as that robot's: it is
the last step of its status, and it goes out of date when the robot or the log changes.

## The log

A CSV file with a header, or JSON (a list of rows, or an object with `records`):

| Columns | Unit | Needed for |
|---|---|---|
| `t`, `fx`, `fy`, `fz` | s, N | slip |
| `x`, `y`, `z` | m (`length_unit_scale_to_mm` for others) | where the tool stood still |
| `x_cmd`, `y_cmd`, `z_cmd` | the same | telling a jam from a deliberate press |

**Load an example** on the page puts in a small synthetic log with one slip and one jam.

## Slip

A contact carries sideways force up to `friction_mu` times the force that presses it. Where the log
stays at 95% of that limit or above for `min_slip_s` (0.02 s), the contact counts as slipping. The
result gives each slip with its time and forces, how close the rest of the log came, and
`press_with_at_least_n`, the press that carries the largest sideways force seen, with
`suggested_press_n` at the safety factor. While a contact slides it cannot show how much more it
would have had to carry, so the press is a lower bound.

The pressing direction is the axis of the log with the most force, or `normal_axis`. Contact is
where that force is above 10% of its largest steady value, or above `contact_force_n`. If the sensor
reads a force before anything touches, give the free time at the start (`tare_s`).

With `own_fingertip`, the limit is the one of the robot's
[own soft fingertip](bring-your-own-robot.md#your-own-fingertip), where half of that pad slips. That
comes earlier than the friction limit, and the suggested press is read off the same measurement.

The log also shows how much friction the contact had at least (`friction_shown`). When that is more
than 10% above `friction_mu`, the numbers contradict each other: the friction is higher, the press
points along another axis, or the tool leans on a second surface such as the wall of a hole. The
slips are then not counted, and the answer is `slip_unclear`.

## Jam

A tool is stuck where it is under load and covers less than `stall_speed_mm_s` (1 mm/s), or less
than a fifth of what its command covers, for `stall_window_s` (0.25 s). It counts as a **jam** when
the command moves on by more than `jam_behind_mm` (2 mm) without it, until the tool moves again or
the force goes away. Otherwise it is listed as pushing without moving.

`jam_behind_mm` is the tolerance of your task. A tool that reaches its end stop is behind its command
too, by the little that the command overshoots. A compliant robot whose command is meant to push on
into a surface looks exactly like a jam, so give it the depth you command.

## On real insertions

The [Copper Rings Insertion Attempts Dataset](https://doi.org/10.5281/zenodo.6364950) (Simonič and
Majcen Horvat, CC-BY-4.0) has 300 attempts of a Franka Panda pushing a copper ring into a slot, with
the target off by 0 to 3 mm and a force sensor at the wrist. With friction 0.6 and the defaults
above:

| Target off by | Insertions | Median distance behind the command | Jams | Slip can be told |
|---|---|---|---|---|
| 0 mm | 44 | 1.1 mm | 6 (14%) | 17 (39%) |
| 1 mm | 96 | 1.8 mm | 37 (39%) | 27 (28%) |
| 2 mm | 96 | 2.4 mm | 71 (74%) | 61 (64%) |
| 3 mm | 64 | 2.4 mm | 54 (84%) | 58 (91%) |

The further off the target, the more often the check finds a jam. Slip can mostly be told where the
ring sits on top of the part, on one flat surface, and mostly not where it is inside the slot and
leans on its walls. The dataset does not say in its files which attempts went well, so this is not a
hit rate. The files have no time column either; the samples are taken as 100 Hz.
`scripts/studies_robotics/check_ring_insertions.py` repeats it on a download of the data.

In a MuJoCo block that is pulled until it slides, the check reports the slip within 0.1 s before the
block moves (it speaks up from 95% of the limit on).

## Limits

- One contact, one surface, one friction. A wrist sensor that carries several contacts sums them.
- The sensor's weight and inertia loads are not removed, only a constant zero.
- A slip on a surface with less friction than `friction_mu` is not seen.
- These are statements about the logged numbers, not a trained detector. One that learns from logs
  you have labelled is a later step.
