# 3D deformable contact checked against Hertz

`piginot.fem.ipc_contact_3d` solves contact between deformable 3D bodies with an IPC log-barrier and a collision filter. This page shows how its contact force compares with Hertz's solution for a sphere pressed into a flat, and what the check found and fixed in the solver.

This is a numerical check against an analytical solution. It is not experimental validation, and the solver stays a library function: it is not a capability and has no Workbench page yet.

## The check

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

## Results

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

## What the check fixed

Before this check the solver failed on this problem with `line_search_failed` at moderate indentations. Two causes were found and fixed:

1. **The broad phase dropped contact pairs.** The spatial hash put any triangle whose box covered more than 512 hash cells into a single cell. A vertex near such a triangle, away from its corner, was never paired with it. The barrier energy then jumped when the pair appeared, and the collision filter let a body pass through a large face. Large triangles are now checked against every vertex, and the hash cell is sized to the typical triangle. `tests/fem/test_ipc_contact_3d_hertz.py` has a small block over a single 10 mm face: on the old code the pairs were missed and the block passed through the face.
2. **The line search stalled near convergence.** When the predicted energy drop is smaller than the rounding error of the summed element energies, the Armijo test cannot decide. Inside that floor a step is now taken only if it lowers the residual.

## Scope

- Quasi-static, frictionless, small indentation ($\delta / R < 0.02$). Friction, impact and large sliding are not checked here.
- Point-triangle pairs only; edge-edge pairs are off in this check because the contact is between a convex tip and a flat.
- The status in [Limitations](limitations.md) stays *Implemented, not verified* until the solver has a capability, a Workbench page, and a check on a problem with a second body that deforms.
