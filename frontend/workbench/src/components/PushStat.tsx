import { Card, Stat } from "../kit";
import type { PushDoc } from "../lib/robotics";
import { formatNumber } from "../lib/run";

/** The push a stand or a walk had to take. */
export function PushStat({ push }: { push: PushDoc }) {
  return (
    <Card>
      <Stat
        label="Push"
        value={<span className="mono">{`${formatNumber(Math.hypot(...push.force_n))} N for ${formatNumber(push.duration_s)} s`}</span>}
        hint={`on ${push.link} at ${formatNumber(push.start_s)} s; impulse ${formatNumber(push.impulse_n_s)} N s`}
      />
    </Card>
  );
}
