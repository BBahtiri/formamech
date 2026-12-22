import { Link } from "react-router-dom";
import { capabilityLabel } from "../lib/labels";
import { stepAnchor } from "../lib/robotStatus";

/**
 * A link to a step under Robotics > Your robot, by its capability. Use it instead of a step number in text: numbers
 * go stale when a step is added.
 */
export function RobotStepLink({
  capability,
  children,
  onClick,
}: {
  capability: string;
  children?: string;
  /** Fills in the step the link goes to, for example. */
  onClick?: () => void;
}) {
  return (
    <Link
      to={{ pathname: "/p/robotics", search: "?controller=robot", hash: `#${stepAnchor(capability)}` }}
      title={capability}
      onClick={onClick}
    >
      {children ?? capabilityLabel(capability)}
    </Link>
  );
}
