# A soft finger that notices its own material drift

A soft finger softens in service. One overstretch leaves Mullins damage, a cut removes material, the elastomer ages. A controller that keeps the stiffness it was commissioned with then pushes the finger further than it thinks, and a safety filter built on that model guards the wrong limit.

`control.soft_finger_self_check` lets the robot notice that from its own sensors, stop, measure itself again and re-qualify its safety filter before it grasps again. In the Workbench it is the **Material drift** tab under *Robotics > Controllers*.

```bash
formamech agent invoke control.soft_finger_self_check --workspace ./study \
  --args-json '{"drift": "cut", "severity": 0.3, "drift_start_s": 9}'
```

## What happens in a run

1. **Commissioning.** The finger is preconditioned with three grasps (which removes the first-cycle Mullins softening), then excited with a bounded multi-sine force. The robot fits its *self-model* from that data and calibrates the margin of the adaptive conformal safety filter on the held-out part.
2. **Work.** The finger grasps repeatedly: feedforward from the self-model plus feedback, every command through the filter. The filter predicts the deflection over the next 40 ms with the self-model and keeps it below the limit less the margin.
3. **Watch.** Every 50 ms the robot checks the energy balance of its self-model (below). After a baseline of 5.4 s of normal work it runs a CUSUM on it.
4. **Drift.** The finger is overloaded by a jam (Mullins damage below the new maximum strain energy), cut (a fraction of its stiffness gone) or ages (stiffness down, damping up). The `none` option keeps it healthy, to see false alarms.
5. **Response.** When the CUSUM crosses its threshold the filter holds the finger (it releases the grasp). At rest, the finger is excited again, staying below the deflection it has already reached, so the probe cannot add Mullins damage, and below 75 % of the limit assuming it may have lost up to half its stiffness. The self-model is re-fitted and the filter re-calibrated. Work resumes only if that re-qualifies; otherwise the finger tries once more and then stays out of service.

The same task, finger and drift are also run without self-awareness (the commissioned model and the adaptive filter alone), so the result shows what noticing is worth.

## The self-model and the energy balance

The robot describes its finger in one bending coordinate `q` (tip deflection, mm) as a port-Hamiltonian system with the actuator force `u` as input and the tip speed `y = dq/dt` as output:

    H(q, p) = p^2 / (2 m) + k1 q^2 / 2 + k3 q^4 / 4
    dH/dt  = u y - c y^2

It fits `k1, k3, c` by impulse balance over 40 ms windows (no differentiated acceleration) under the bounds `k1 > 0, k3 >= 0, c >= 0`, so the model is passive by construction. The fit keeps the last quarter of the windows out and reports their R².

Over each 50 ms window the watch computes the residual `r = ΔH - ∫(u y - c y²) dt` from the measured deflection, speed and command. A wrong stiffness is a wrong conservative potential: its residual changes sign with the direction of motion and cancels over a cycle. A wrong damping always has the same sign. So the residual is split into an elastic statistic `sign(Δq) r / E` and a dissipative one `r / E` (`E` the energy the actuator put in), each standardized against its own spread in loading, unloading and holding windows during the baseline. The alarm names the channel that moved.

The largest CUSUM value is also handed to the safety filter as its out-of-distribution distance: margins widen while evidence of drift builds, and the filter holds the finger when the CUSUM crosses its threshold. This reuses `piginot.robotics.adaptive_cbf.AdaptiveConformalCbfFilter`.

The lifecycle is the registered state machine `formamech.robotics.material_self_awareness` (`describe_state_machines` over MCP).

## What it writes to the project

- `robotics/self_awareness/run_<receipt>.json`: the whole run, with its receipt.
- `robotics/self_awareness/self_model.json`: the finger's latest self-model, its state (at work or out of service) and the number of re-qualifications, always `NOT_VERIFIED`.

## How well it works on the built-in finger

With the defaults (CUSUM `k = 1`, `h = 10`):

| Drift | Noticed after |
|---|---|
| None (16 healthy runs of 60 s) | no false alarm; highest watch value 8 of 10 |
| Cut, 30 % of the stiffness | 0.6 to 3 s |
| Cut, 15 % | about 1.3 s |
| Cut, 10 % | 1.3 to 3 s, and missed in some runs |
| Ageing, 20 % over 4 s | about 3 s |
| Overload jam | during the jam (an external push breaks the balance); the re-fit then finds the Mullins softening, about 9 % at the grasp |

The default threshold leaves little headroom over the healthy runs because the finger has dynamics the self-model leaves out (stress relaxation and Mullins softening), which make the residual follow the grasp cycle. Raise `cusum_h` for a longer task or a noisier finger, at the cost of slower detection.

On these runs the adaptive filter alone also kept the finger within its limit after the drift. What self-awareness adds is a model that matches the finger again: the grasp is tracked more closely, the filter lets go of the grasp less often, and the run states how much stiffness was lost. It costs the time to measure (about 5 s per re-qualification).

## Scope

- The finger is simulated and stands in for hardware. It has what the self-model leaves out (a Maxwell arm and Ogden-Roxburgh Mullins softening on the lumped strain energy, the law `fem.solve_visco_hysteresis_3d` uses per quadrature point) plus sensor noise. The built-in finger is illustrative, not a measured actuator; its parameters can be set with `finger`.
- One bending coordinate. A finger with several modes, or a Cosserat arm, needs a self-model with more coordinates.
- A re-measured finger is `NOT_VERIFIED`. Its safety margin is split-conformal and adaptive: a statistical bound, not a formal guarantee.
- The excitation is a deliberate motion. In a setting where any unplanned motion is unsafe (medical, near people), the re-measurement needs its own approval.
