# 3D contact checked against Hertz

Two solvers for contact in 3D are compared here with Hertz's solution for round bodies pressed together:

1. [Contact on your part](#contact-on-your-part): what `fem.solve_sdf_contact_3d` runs when a tool or
   another part is pressed into [your own part](analyses-on-your-part.md).
2. [The IPC barrier solver](#the-ipc-barrier-solver) `piginot.fem.ipc_contact_3d`, a library function for
   several bodies with friction.

Both are numerical checks against an analytical solution, not experimental validation.

## Contact on your part

A rigid ball ($R = 20$ mm) is pressed into a block, and a dome ($R = 60$ mm) into a block of the same
material, each to three depths on three meshes, with quadratic tetrahedra (`TET10`). The meshes are made
the way the capability makes them, with a number of elements across the width of the contact. The
capability takes **four** by itself. The table shows force, contact area and largest pressure over those of
Hertz:

| Case | Depth (mm) | 2 elements across | 4 elements across | 6 elements across |
|---|---|---|---|---|
| Rigid ball | 0.05 | 0.941, 1.13, 0.84 | **0.972, 1.08, 0.91** | 0.983, 1.07, 0.95 |
| Rigid ball | 0.1 | 0.946, 1.11, 0.80 | **0.975, 1.08, 0.91** | 0.986, 1.07, 0.94 |
| Rigid ball | 0.2 | 0.948, 1.13, 0.79 | **0.979, 1.09, 0.92** | 0.989, 1.08, 0.94 |
| Dome and block | 0.02 | 0.980, 0.99, 0.87 | **0.989, 1.04, 0.95** | 0.996, 1.01, 0.97 |
| Dome and block | 0.05 | 0.978, 1.11, 0.83 | **0.992, 1.03, 0.94** | 0.995, 1.02, 0.97 |
| Dome and block | 0.1 | 0.983, 1.01, 0.88 | **0.996, 1.03, 0.94** | 0.999, 1.04, 0.96 |

With the mesh that the capability chooses, the force is within 2.8 % of Hertz, the area within 9 % and the
largest pressure within 9 %. All three come closer as the mesh gets finer. The pressure is the least exact.

Hertz holds for bodies that are large beside the contact. With a block half as large again under the ball,
the force changes by 0.2 % at most.

`scripts/verify_part_contact.py` runs the study and writes
[`part_contact_check.json`](assets/validation/part_contact_check.json).

## The IPC barrier solver

`piginot.fem.ipc_contact_3d` solves contact between deformable 3D bodies with an IPC log-barrier and a
collision filter. It is a library function: no capability runs it. This part shows how its contact force
compares with Hertz's solution, and what the check found and fixed in the solver.

### The check

A near-rigid indenter (1000 times stiffer than the block) with a paraboloid tip, $z = r^2 / 2R$ with $R = 20$ mm, is pushed into an elastic block ($E = 10$ MPa, $\nu = 0.3$). For a rigid indenter on an elastic half-space Hertz gives

$$
F = \tfrac{4}{3}\, E^{*} \sqrt{R}\, \delta^{3/2}, \qquad E^{*} = \frac{E}{1 - \nu^{2}}.
$$

The model is a quarter (symmetry planes $x = 0$ and $y = 0$). The block is 15 mm wide and 15 mm deep with its base held, and both bodies are meshed with linear tetrahedra graded toward the contact. The force is the barrier force on the indenter and $\delta$ is the downward displacement of the block's top under the tip.

```python
from piginot.fem.ipc_hertz_check import HertzCheckConfig, run_hertz_check

report = run_hertz_check(
    (0.05, 0.1, 0.2), HertzCheckConfig(block_cells=14, indenter_cells=8)
)
for p in report.points:
    print(p.indentation_mm, p.force_n, p.hertz_force_n, p.force_ratio)
print(report.fitted_exponent)  # Hertz: 1.5
```

`scripts/verify_ipc_hertz.py` runs the mesh study below and writes [`ipc_hertz_check.json`](assets/validation/ipc_hertz_check.json).

### Results

**Mesh study**, one indentation (indenter top moved 0.1 mm past first contact):

| Cells per side (block, indenter) | $\delta$ (mm) | $F$ (N) | Hertz $F$ (N) | $F / F_{\text{Hertz}}$ |
|---|---|---|---|---|
| 6, 4 | 0.1295 | 4.333 | 3.052 | 1.420 |
| 8, 5 | 0.1296 | 3.665 | 3.058 | 1.198 |
| 10, 6 | 0.1297 | 3.734 | 3.061 | 1.220 |
| 14, 8 | 0.1298 | 3.502 | 3.064 | 1.143 |
| 20, 10 | 0.1298 | 3.430 | 3.066 | 1.119 |

**Indentation sweep** on the 14, 8 mesh:

| $\delta$ (mm) | Hertz contact radius (mm) | $F$ (N) | Hertz $F$ (N) | $F / F_{\text{Hertz}}$ |
|---|---|---|---|---|
| 0.0799 | 1.26 | 1.767 | 1.479 | 1.195 |
| 0.1298 | 1.61 | 3.502 | 3.064 | 1.143 |
| 0.2297 | 2.14 | 8.564 | 7.214 | 1.187 |

The fitted exponent of $F$ against $\delta$ is **1.496** (Hertz: 1.5). Every solve converged.

The force comes out above Hertz on every mesh and the gap shrinks as the mesh is refined. Two things keep it above Hertz: linear tetrahedra are stiff on coarse meshes, and the block is finite with its base held, so it is stiffer than a half-space. The barrier holds the surfaces about 0.03 mm apart (below `d_hat`), so the bodies never interpenetrate.

### What the check fixed

Before this check the solver failed on this problem with `line_search_failed` at moderate indentations. Two causes were found and fixed:

1. **The broad phase dropped contact pairs.** The spatial hash put any triangle whose box covered more than 512 hash cells into a single cell. A vertex near such a triangle, away from its corner, was never paired with it. The barrier energy then jumped when the pair appeared, and the collision filter let a body pass through a large face. Large triangles are now checked against every vertex, and the hash cell is sized to the typical triangle. `tests/fem/test_ipc_contact_3d_hertz.py` has a small block over a single 10 mm face: on the old code the pairs were missed and the block passed through the face.
2. **The line search stalled near convergence.** When the predicted energy drop is smaller than the rounding error of the summed element energies, the Armijo test cannot decide. Inside that floor a step is now taken only if it lowers the residual.

### Scope

- Quasi-static, frictionless, small indentation ($\delta / R < 0.02$). Friction, impact and large sliding are not checked here.
- Point-triangle pairs only; edge-edge pairs are off in this check because the contact is between a convex tip and a flat.
- For a tool or a second part pressed into a part of yours, use the contact above: it is closer to Hertz and
  much faster. This solver is for bodies that slide with friction or meet in several places.
