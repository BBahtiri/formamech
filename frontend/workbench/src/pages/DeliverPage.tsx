import { useState } from "react";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { ExportCard } from "../components/ExportCard";
import { ReadinessCard } from "../components/ReadinessCard";
import { EmptyState, Spinner } from "../kit";
import type { Envelope } from "../api/types";
import { useCapability, useProject } from "../lib/queries";
import { PageView } from "./PageView";
import { ResultView } from "./ResultView";

function Fmu() {
  const { data: cap } = useCapability("export.fmu");
  const [env, setEnv] = useState<Envelope | null>(null);
  if (!cap) return <Spinner />;
  return (
    <div className="stack">
      <p className="muted">
        Packages a verified bundle as an FMI 3.0 co-simulation unit for other simulation tools. It needs a
        verified bundle; the surrogates trained on the Surrogate page are parametric bundles and cannot be
        exported this way yet.
      </p>
      <CapabilityRunner
        cap={cap}
        initial={{ output_path: "exports/model.fmu" }}
        runLabel="Export FMU"
        onResult={setEnv}
      />
      {env ? <ResultView env={env} /> : null}
    </div>
  );
}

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
            <h2>Export a model as FMU</h2>
            <Fmu />
          </section>
          <h2>All deliver capabilities</h2>
        </>
      }
    />
  );
}
