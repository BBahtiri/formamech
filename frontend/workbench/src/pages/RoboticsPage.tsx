import { SafetyExplorer } from "../components/SafetyExplorer";
import { SoftRobotCards } from "../components/SoftRobotCards";
import { PageView } from "./PageView";

/** Robotics hub: soft-robot physics, then the contact safety filter you can try on the spot. */
export function RoboticsPage() {
  return (
    <PageView
      pageId="robotics"
      lead={
        <>
          <section className="stack">
            <h2>Soft-robot physics</h2>
            <p className="muted">
              Actuators, tendon arms and tactile fingers are analyses like any other: they use the material and
              geometry of this project. Each card opens the Analysis page ready on that physics.
            </p>
            <SoftRobotCards />
          </section>
          <section className="stack">
            <h2>Safety filter</h2>
            <SafetyExplorer />
          </section>
          <p className="muted">
            Controllers (MPC, shape control, tactile slip estimation) are not available from the Workbench yet.
          </p>
          <h2>All robotics capabilities</h2>
        </>
      }
    />
  );
}
