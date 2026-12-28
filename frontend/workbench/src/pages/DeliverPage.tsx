import { Link } from "react-router-dom";
import { BushingLink } from "../components/BushingLink";
import { CapabilityTool } from "../components/CapabilityTool";
import { EdgeRuntimeExport } from "../components/EdgeRuntimeExport";
import { ExportCard } from "../components/ExportCard";
import { FmuExport } from "../components/FmuExport";
import { ReadinessCard } from "../components/ReadinessCard";
import { UmatExport } from "../components/UmatExport";
import { RobotStepLink } from "../components/RobotStepLink";
import { EmptyState } from "../kit";
import { useProject } from "../lib/queries";
import { formatNumber } from "../lib/run";
import { effectiveStiffness, useLatestResult } from "../lib/stiffness";
import { PageView } from "./PageView";

/** Deliver hub: check readiness, then export what you can hand to someone else. */
export function DeliverPage() {
  const project = useProject().data;
  const hasStudy = (project?.results.length ?? 0) > 0;
  // The MuJoCo fragment starts from the part's own stiffness when a static solve exists, not from placeholders.
  const solve = useLatestResult("fem.solve_3d_solid", (r) => r.converged !== false);
  const k = solve ? effectiveStiffness(solve.result) : null;
  const stiffness = [1000, 1000, 1000];
  if (k) stiffness[k.axis] = Number(k.nPerM.toPrecision(3));
  return (
    <PageView
      pageId="deliver"
      lead={
        <>
          <ReadinessCard heading="Before you hand this over" />
          <section className="stack">
            <h2>Export the 3D result</h2>
            {hasStudy ? (
              <ExportCard />
            ) : (
              <EmptyState title="Nothing to export yet" detail="Run an analysis first. The export carries its mesh and fields." />
            )}
          </section>
          <section className="stack">
            <h2>Export a surrogate as FMU</h2>
            <FmuExport />
          </section>
          <section className="stack">
            <h2>Put a surrogate on a controller</h2>
            <EdgeRuntimeExport />
          </section>
          <section className="stack">
            <h2>Hand a material to your solver</h2>
            <UmatExport />
            <BushingLink detail="A calibrated bushing goes out as an Abaqus Prony card, a checked small-strain UMAT and a force-element card." />
          </section>
          <section className="stack">
            <h2>Hand a compliant link to a robot simulator</h2>
            <div className="banner" role="note">
              <span className="eyebrow">Whole robot</span>
              <span>
                To hand over your robot with the part on it, measure the part&apos;s six-axis stiffness, export the robot to
                URDF, MJCF and USD with a read-back check, and generate a ROS 2 safety node as a package you can build. For
                Simscape Multibody, reduce the part to a flexible body checked against its full mesh and export it with the
                robot.{" "}
                <Link to="/p/robotics?controller=robot">Open Your robot on Robotics</Link>
              </span>
            </div>
            <div className="banner" role="note">
              <span className="eyebrow">Contact with a person</span>
              <span>
                Before a collaborative cell is measured, pre-check the force and pressure your tool&apos;s contact face would put
                on each body region against the limits you enter, and get a pad that passes as a STEP file.{" "}
                <Link to="/p/robotics?controller=robot#contact-with-a-person">Open these steps on Robotics</Link>
              </span>
            </div>
            <div className="banner" role="note">
              <span className="eyebrow">Evidence for the robot</span>
              <span>
                For the person who judges whether your robot is safe: one page and a ZIP with your requirements, the checks
                that answer them, the run behind every number, and first of all what is still open.{" "}
                <RobotStepLink capability="export.robot_evidence_package">Collect it on Robotics</RobotStepLink>
              </span>
            </div>
            <CapabilityTool
              key={k ? `k-${solve?.jobId}` : "placeholder"}
              capability="export.mujoco_compliance"
              title="MuJoCo model fragment"
              intro={
                <>
                  Writes an MJCF fragment with one sliding joint per axis carrying the stiffness and damping you give,
                  and a manifest that records the file hash.{" "}
                  {k ? (
                    <>
                      The {"xyz"[k.axis]} stiffness is filled from your latest static analysis: load{" "}
                      {formatNumber(k.loadN)} N over peak displacement {formatNumber(k.peakDisplacementMm)} mm, about{" "}
                      {formatNumber(k.nPerM)} N/m. That is a single secant estimate along the load, not a stiffness
                      matrix. The other axes and the force limit are placeholders: set them from your own analysis and
                      safety case.
                    </>
                  ) : (
                    <>
                      The values below are placeholders. Run a static analysis on the Analysis page to fill the stiffness
                      along the load from your part, and set the force limit from your safety case.
                    </>
                  )}
                </>
              }
              initial={{
                component_name: "finger",
                stiffness_xyz_n_per_m: stiffness,
                damping_xyz_n_s_per_m: [1, 1, 1],
                mass_kg: 0.02,
                max_safe_force_n: 10,
                output_dir: "exports/mujoco",
              }}
              runLabel="Export for MuJoCo"
              view={() => null}
            />
            <CapabilityTool
              capability="export.ros2_safety_node"
              title="ROS 2 safety node interface"
              intro={
                <>
                  Writes the interface contract of a safety node: which topics it listens to and publishes, the message
                  types, the control rate and what it does when it cannot vouch for a command. It is a specification to
                  implement against, not generated code. For a node you can build and run, with your robot&apos;s joint
                  limits, use <RobotStepLink capability="export.ros2_robot_safety_package">the safety node for your robot</RobotStepLink>{" "}
                  on Robotics. A humanoid&apos;s balance or walking controller is there too,{" "}
                  <RobotStepLink capability="export.humanoid_controller_c99">as C code for its own computer</RobotStepLink>.
                </>
              }
              initial={{ node_name: "grip_guard", control_rate_hz: 200, output_dir: "exports/ros2" }}
              runLabel="Export the interface"
              view={() => null}
            />
          </section>
        </>
      }
    />
  );
}
