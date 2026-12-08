import { useState } from "react";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { JobCard } from "../components/JobCard";
import { ParametricExplorer } from "../components/ParametricExplorer";
import { ReuseGate } from "../components/ReuseGate";
import { SessionCard } from "../components/SessionCard";
import { Spinner } from "../kit";
import { useCapability } from "../lib/queries";
import { PageView } from "./PageView";

function Train() {
  const { data: cap } = useCapability("surrogate.train_parametric_3d");
  const [jobId, setJobId] = useState<string | null>(null);
  if (!cap) return <Spinner />;
  return (
    <details>
      <summary>Train a new surrogate</summary>
      <div className="stack" style={{ marginTop: 12 }}>
        <p className="muted">
          Trains a geometry-aware surrogate for the parametric part. The preset is deliberately tiny so you can
          see the whole flow in seconds, and its predictions are not accurate. Raise the number of designs
          and epochs for anything you intend to rely on. Training runs as a background job and the result
          appears above.
        </p>
        <CapabilityRunner
          cap={cap}
          initial={{ output_dir: "surrogates/demo", train_count: 8, epochs: 4, mesh_size_mm: 10 }}
          runLabel="Start training"
          onJob={(j) => setJobId(j.id)}
        />
        {jobId ? <JobCard jobId={jobId} /> : null}
      </div>
    </details>
  );
}

/** Surrogate hub: predict, train, decide whether to reuse, then everything else. */
export function SurrogatePage() {
  return (
    <PageView
      pageId="surrogate"
      lead={
        <>
          <SessionCard show={["bundle", "budget"]} />
          <section className="stack">
            <h2>Predict with a trained surrogate</h2>
            <ParametricExplorer />
            <Train />
          </section>
          <ReuseGate />
          <h2>All surrogate capabilities</h2>
        </>
      }
    />
  );
}
