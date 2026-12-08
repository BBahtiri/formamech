import { ExportCard } from "../components/ExportCard";
import { FmuExport } from "../components/FmuExport";
import { ReadinessCard } from "../components/ReadinessCard";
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
          <h2>All deliver capabilities</h2>
        </>
      }
    />
  );
}
