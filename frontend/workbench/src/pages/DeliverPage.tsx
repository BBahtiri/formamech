import { CapabilityTool } from "../components/CapabilityTool";
import { ExportCard } from "../components/ExportCard";
import { FmuExport } from "../components/FmuExport";
import { ReadinessCard } from "../components/ReadinessCard";
import { UmatExport } from "../components/UmatExport";
import { EmptyState } from "../kit";
import { useProject } from "../lib/queries";
import { PageView } from "./PageView";

/** Deliver hub: check readiness, then export what you can hand to someone else. */
export function DeliverPage() {
  const project = useProject().data;
  const hasStudy = (project?.results.length ?? 0) > 0;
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
            <h2>Hand a material to your solver</h2>
            <UmatExport />
          </section>
          <section className="stack">
            <h2>Hand a compliant link to a robot simulator</h2>
            <CapabilityTool
              capability="export.mujoco_compliance"
              title="MuJoCo model fragment"
              intro={
                <>
                  Writes an MJCF fragment with one sliding joint per axis carrying the stiffness and damping you give,
                  and a manifest that records the file hash. The values below are placeholders. Replace them with the
                  stiffness from your analysis and the force limit from your safety case.
                </>
              }
              initial={{
                component_name: "finger",
                stiffness_xyz_n_per_m: [1000, 1000, 1000],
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
                  implement against, not generated code.
                </>
              }
              initial={{ node_name: "grip_guard", control_rate_hz: 200, output_dir: "exports/ros2" }}
              runLabel="Export the interface"
              view={() => null}
            />
          </section>
          <h2>All deliver capabilities</h2>
        </>
      }
    />
  );
}
