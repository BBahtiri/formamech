import { Card, Stat } from "../kit";
import type { RunSpeed } from "../lib/robotics";
import { formatNumber } from "../lib/run";

/** How fast a run's control loop was computed: could this step keep up with a robot in real time? */
export function RunSpeedStat({ speed, steps }: { speed: RunSpeed; steps: number }) {
  const budget = formatNumber(speed.step_budget_ms);
  return (
    <Card>
      <Stat
        label="Speed of the run"
        value={<span className="mono">{`${speed.factor.toFixed(speed.factor < 10 ? 1 : 0)}x real time`}</span>}
        hint={`a ${budget} ms step took ${formatNumber(speed.mean_step_ms)} ms on average on the computer that ran it, simulated floor included; slowest ${formatNumber(speed.max_step_ms)} ms, ${speed.late_steps} of ${steps} steps over ${budget} ms`}
      />
    </Card>
  );
}
