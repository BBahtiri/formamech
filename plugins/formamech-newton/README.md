# formamech-newton

Optional plugin that lets FormaMech's `run_batched_newton_rollout` step a deformable object with
[Newton](https://github.com/newton-physics/newton) (built on NVIDIA Warp) instead of the built-in
spring-damper model.

Newton and Warp are Apache-2.0; this plugin is MIT. It is a separate distribution so the core
`formamech` install stays light.

```python
from piginot.robotics.newton_warp_bridge import run_batched_newton_rollout
summary = run_batched_newton_rollout(nodes_mm, tool_traj_mm, object_step_fn="newton",
                                     object_step_kwargs={"tets": tets, "youngs_mpa": 0.5, "poisson": 0.3})
```

FormaMech uses mm and N, Newton uses SI; the conversion lives in `object_step.py`.
CPU Warp is enough for development and CI; GPU is optional.
