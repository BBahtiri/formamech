# Contact with a person: an ISO 10218-2 force and pressure pre-check

A collaborative robot may touch a person when the force and pressure of the contact stay below
limits for each body region (power and force limiting in ISO 10218-2). Those values are measured on
the finished cell, with a measuring device: a spring with the body region's spring constant under a
soft layer, and pressure-sensitive film between the layer and the tool. FormaMech computes the same
quantities while the gripper is still a CAD part, so you see which part of its contact face would
fail and what change would pass before you build it. It is a **pre-check**: the result is numerical,
and the cell still has to be measured.

Three capabilities do it, on the Robotics page (**Controllers → Your robot**, steps 18 to 20), the CLI,
the MCP server and the SDK. The Deliver page points to them.

| Capability | What it does |
|---|---|
| `robotics.robot_effective_mass` | The mass a person would feel at the tool, at a pose and along a direction, from the imported robot with its mounted part. |
| `robotics.contact_pressure_check` | Presses the part's contact face into each body region's soft layer with contact FEM, and compares the collision and clamping force and pressure, zone by zone, with your limits. Saved as `robots/contact_pressure_check.json`. A job. |
| `robotics.contact_pad_redesign` | Tries the least change that passes: rounder edges, then a compliant pad, and writes a pad that passes as `robots/contact_pad.step`. A job. |

```bash
formamech agent invoke robotics.robot_effective_mass --workspace ./study \
  --args-json '{"joint_positions": [0, 45, -100, 0, -35, 0]}'
formamech agent invoke robotics.contact_pressure_check --workspace ./study --args-json @check.json
formamech agent invoke robotics.contact_pad_redesign --workspace ./study
```

## You enter the body-region values

FormaMech ships no body-region limits. For each region the tool may touch you give its quasi-static
force and pressure limits (N, N/cm²), the factor the transient limits lie above them, its effective
mass (kg) and spring constant (N/mm), the Young's modulus and thickness of its soft layer, and the
**source** of those values: the standard you work to, the measuring device you will use, your risk
assessment. A region without a source is refused, and the source is printed next to every verdict.

```json
{
  "speed_mm_s": 250,
  "clamp_force_n": 60,
  "edge_radius_mm": 0.5,
  "joint_positions": [0, 45, -100, 0, -35, 0],
  "body_regions": [
    {
      "name": "back of the hand",
      "max_force_n": 0, "max_pressure_n_per_cm2": 0, "transient_factor": 2,
      "effective_mass_kg": 0, "spring_constant_n_per_mm": 0,
      "layer_youngs_modulus_mpa": 0, "layer_thickness_mm": 0,
      "source": "your standard or risk assessment, with its table and edition"
    }
  ]
}
```

Replace every `0` with your values. Up to eight regions per check.

## What is computed

**The robot.** `robotics.robot_effective_mass` takes the robot imported with
`robotics.import_robot`, with any part mounted with `robotics.mount_part_on_robot`, and returns
`m_u = 1 / (uᵀ J M⁻¹ Jᵀ u)`: `J` is the linear Jacobian of the tool point, `M` the joint-space mass
matrix at the joint positions, and `u` the direction the tool moves (robot base frame, down by
default). A payload adds a point mass at the tool. The joints are taken as free, so brakes, gear
friction and controller stiffness are not in it. The check uses this mass unless you type
`robot_effective_mass_kg`.

**The contact.** The contact face is a flat face of the part from the Geometry page, aligned with
the part's axes: the face the design brief loads, or the one you name. A face that is not flat or
not aligned is refused with the reason. The face is taken as rigid, with one radius for its edges
(`edge_radius_mm`, 0.5 mm for an edge that is only broken), and pressed squarely into the body
region's soft layer on a rigid backing, a quarter of it by symmetry, with the 3D SDF contact solver
(`fem.solve_sdf_contact_3d` uses the same solver). The layer is meshed finely around the face's
edges. One solve in load steps gives the force against depth; the peak contact pressure (each contact
node's force over its share of the surface) is read for four zones of the face: the face itself, the
two pairs of edges, and the corners. When the force of interest lies beyond the deepest press, it
presses deeper, up to twice.

**A pad.** A pad the tool already has (`pad`) is a layer of its thickness over the tool face,
bonded to the body's layer, with nothing beyond the face. The pressure is then read where the pad
meets the body's layer.

**The collision.** The two-body model of ISO/TS 15066 Annex A: the robot's and the body region's
effective masses meet at the relative speed, and the kinetic energy of the reduced mass
`E = μ v² / 2`, `μ = (1/m_R + 1/m_H)⁻¹`, is taken up by the layer (the area under the force-depth
curve) and the region's spring (`F² / 2K`). The force where both add up to `E` is the peak force,
compared with `transient_factor × max_force_n`; each zone's pressure at that force is compared with
`transient_factor × max_pressure_n_per_cm2`. The highest safe speed is the speed at which the first
of the two limits is reached.

**Clamping.** With `clamp_force_n`, each zone's pressure at that force is compared with the
quasi-static limits.

Each zone gets a verdict: within your limits, over them, or **beyond the solved range** when the
force lies past the deepest press that converged and no limit is crossed yet. A highest safe speed
that rests on the end of the solved range is marked "at least".

## The least change that passes

`robotics.contact_pad_redesign` reads the saved check and tries, least change first:

1. rounder edges (`edge_radii_mm`, default 1, 2, 3 and 5 mm, up to half the face's shorter side);
2. a compliant pad over the face on the roundest edges, thin and stiff first (`moduli_mpa`, default
   5, 2 and 1 MPa), then thicker (`thicknesses_mm`, default 3, 5 and 8 mm).

Each change is solved first on the body region that failed worst, and only a change that passes
there is tried on the others; the first that passes all of them is the design, with its highest
safe speed. Rounder edges are a radius to set in your CAD. A pad is written as STEP, a block of the
face's size and the pad's thickness with its outer edges rounded, to bond onto the face (it needs the
`formamech[cad-occ]` extra; without it the result says so and gives the dimensions). Run the check
again on the changed part before you measure.

## How long it takes

One solve takes from about ten seconds for a small face to about 30 s for a 20 × 10 mm face on a
2 mm layer on a laptop CPU, a little more with a pad; a check of three body regions with the deeper
presses it may need can take a few minutes. A call stops starting new work when its time runs
short (each call has a ceiling of two minutes by default) and says so instead of guessing:

- the check lists a body region it had no time for as unsolved, "out of time": run the check again
  with that region alone;
- the redesign lists the changes it did not try yet. Run it again with the same settings and it goes
  on from the changes already tried (`start_over` tries them all again).

A solve under way when the time runs short stops after its current load step and keeps the steps it
solved, so the verdict there may read "beyond the solved range".

## What it does not tell you

- It is not a measurement and does not show that the cell meets ISO 10218-2. The result lists what
  is still to measure: force and pressure at each contact situation on the real robot with the
  measuring device and film, the robot's speed and effective mass at contact including how it stops,
  the real pad and layer materials, the tool's real edges, and every body region and contact
  situation from the risk assessment.
- The tool is rigid, which overestimates the pressure of a tool that gives way. The face is pressed
  squarely; an edge-first contact of a tilted tool is not covered.
- The peak nodal pressure at an edge sharper than the elements depends on the mesh.
- The materials are hyperelastic without rate effects.

Every number is numerical verification of the discrete model, never experimental validation.
