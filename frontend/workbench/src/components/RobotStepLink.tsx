import { Link } from "react-router-dom";
import { capabilityLabel } from "../lib/labels";
import { stepAnchor } from "../lib/robotStatus";

/**
 * A link to a step under Robotics > Your robot, by its capability. Use it instead of a step number in text: numbers
 * go stale when a step is added.
 */
export function RobotStepLink({ capability, children }: { capability: string; children?: string }) {
  return (
    <Link
      to={{ pathname: "/p/robotics", search: "?controller=robot", hash: `#${stepAnchor(capability)}` }}
      title={capability}
    >
      {children ?? capabilityLabel(capability)}
    </Link>
  );
}
