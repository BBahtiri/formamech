import { useState } from "react";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { CapabilityTool } from "../components/CapabilityTool";
import { HeatLoads } from "../components/HeatLoads";
import { JobCard } from "../components/JobCard";
import { JudgeDesigns } from "../components/JudgedDesigns";
import { ChooseMethod } from "../components/MethodChoice";
import { ParametricExplorer } from "../components/ParametricExplorer";
import { PartLoads } from "../components/PartLoads";
import { ReuseGate } from "../components/ReuseGate";
import { SessionCard } from "../components/SessionCard";
import { TEACH_SOLVER, TaughtSolverResult } from "../components/TaughtSolver";
import { Spinner } from "../kit";
import { useCapability } from "../lib/queries";
import { useHashScroll } from "../lib/scroll";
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

/** Make the exact solves of the project's part faster, whatever the loads. */
function TeachSolver() {
  const { data: cap } = useCapability(TEACH_SOLVER);
  useHashScroll("teach-solver", cap !== undefined);
  return (
    <div id="teach-solver">
      <CapabilityTool
        capability={TEACH_SOLVER}
        title="Teach the solver your part"
        intro={
          <p>
            For a part you will solve again and again under changing loads. The solver practises on a coarse mesh of it,
            and from then on the static stress analysis, the part check and the candidate ranking start close to their
            answer. The results stay the same, only the iterations get fewer. A dry run says how long it takes and
            after how many solves it has paid off.
          </p>
        }
        runLabel="Teach the solver"
        view={(result) => <TaughtSolverResult result={result} />}
      />
    </div>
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
          <JudgeDesigns />
          <TeachSolver />
          <ChooseMethod />
          <PartLoads />
          <HeatLoads />
          <ReuseGate />
        </>
      }
    />
  );
}
