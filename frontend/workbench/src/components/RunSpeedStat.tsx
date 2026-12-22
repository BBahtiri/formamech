import { Card, Stat } from "../kit";
import type { RunSpeed } from "../lib/robotics";
import { formatNumber } from "../lib/run";

/** How many steps missed their time, and whether the controller or the computer was the cause. */
function lateSteps({ late_steps: late, paused_steps: paused }: RunSpeed, steps: number, budget: string): string {
  if (late === 0) return `none of ${steps} steps over ${budget} ms`;
  const count = `${late} of ${steps} steps over ${budget} ms`;
  if (!paused) return count;
  return paused === late
    ? `${count}, because the computer paused the run`
    : `${count}, ${paused} of them because the computer paused the run`;
}

/** How fast a run's control loop was computed: could this step keep up with a robot in real time? */
export function RunSpeedStat({ speed, steps }: { speed: RunSpeed; steps: number }) {
  const budget = formatNumber(speed.step_budget_ms);
  return (
    <Card>
      <Stat
        label="Speed of the run"
        value={<span className="mono">{`${speed.factor.toFixed(speed.factor < 10 ? 1 : 0)}x real time`}</span>}
        hint={
          <>
            {`a ${budget} ms step took ${formatNumber(speed.mean_step_ms)} ms on average on the computer that ran it, simulated floor included; slowest ${formatNumber(speed.max_step_ms)} ms, ${lateSteps(speed, steps, budget)}`}
            {speed.compiled === false ? (
              <>
                {". For steps that stay on time, compile them: "}
                <code className="mono">pip install &apos;formamech[realtime]&apos;</code>
              </>
            ) : null}
            {speed.compiled && speed.warm_up_s && speed.warm_up_s > 5
              ? `. Before it, compiling the step took ${formatNumber(Math.round(speed.warm_up_s))} s, once on a computer`
              : null}
          </>
        }
      />
    </Card>
  );
}
