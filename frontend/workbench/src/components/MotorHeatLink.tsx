import { Link } from "react-router-dom";
import type { JointRun } from "../lib/motorHeat";

/** After a run that kept its joint torques: on to the check whether the motors can keep it up. */
export function MotorHeatLink({ run, what }: { run: JointRun | undefined; what: string }) {
  if (!run) return null;
  return (
    <p className="muted" style={{ margin: 0 }}>
      The joint torques are saved in <span className="mono">{run.file}</span>.{" "}
      <Link to="/p/robotics?controller=robot#motor-heat">Check how long the motors can keep {what}</Link> (step 20).
    </p>
  );
}
