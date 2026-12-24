import { type ReactNode, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { CapabilityRunner } from "../components/CapabilityRunner";
import { CandidatesSection } from "../components/CandidatesSection";
import { DesignResult } from "../components/DesignResult";
import { DesignViewer } from "../components/DesignViewer";
import { JobCard } from "../components/JobCard";
import { LightenPart } from "../components/LightenPart";
import { ReshapePart } from "../components/ReshapePart";
import { Card, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import { useCapability, useFiles } from "../lib/queries";
import type { CostClass } from "../api/types";
import { PageView } from "./PageView";

const METHODS: {
  cap: string;
  title: string;
  detail: string;
  cost: CostClass;
  initial?: Record<string, unknown>;
  button?: string;
  /** Works on the part of the project, with a form of its own. */
  own?: () => ReactNode;
}[] = [
  {
    cap: "design.lighten_part_3d",
    title: "Lighten a part",
    detail: "Cuts pockets into your CAD file where your loads need the least material, checks every version and shows the lightest one that passes.",
    cost: "SOLVER_ORACLE",
    own: LightenPart,
  },
  {
    cap: "design.reshape_part_3d",
    title: "Reshape a part",
    detail: "Moves the flat faces of your CAD file, outwards where the part is too weak and inwards where it is stronger than it has to be, and checks every version.",
    cost: "SOLVER_ORACLE",
    own: ReshapePart,
  },
  {
    cap: "cad.synthesize_brep_3d",
    title: "Create an exact CAD part",
    detail: "Builds a watertight block with bores as a STEP file and checks it by re-importing and solving it with FEM.",
    cost: "SOLVER_ORACLE",
    initial: { output_step: "design/part.step" },
    button: "Create STEP part",
  },
];

function Method({ method }: { method: (typeof METHODS)[number] }) {
  const { data: cap } = useCapability(method.cap);
  const [jobId, setJobId] = useState<string | null>(null);
  if (!cap) return <Spinner />;
  return (
    <div className="stack">
      <CapabilityRunner
        key={cap.name}
        cap={cap}
        initial={method.initial}
        runLabel={method.button}
        onJob={(j) => setJobId(j.id)}
      />
      {jobId ? <JobCard jobId={jobId} renderResult={(e) => <DesignResult env={e} />} /> : null}
      <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner>
    </div>
  );
}

function PastDesigns() {
  const files = (useFiles([".npz"]).data ?? []).filter((f) => /(simp_3d_result|ffd_3d_result)\.npz$/.test(f.path));
  const [open, setOpen] = useState<string>("");
  if (files.length === 0) return null;
  return (
    <section className="stack">
      <h2>Designs in this project</h2>
      <div className="row">
        {files.map((f) => (
          <button key={f.path} className={`chip ${open === f.path ? "chip-active" : ""}`} onClick={() => setOpen(open === f.path ? "" : f.path)}>
            {f.path}
          </button>
        ))}
      </div>
      {open ? (
        <Card>
          <DesignViewer path={open} />
        </Card>
      ) : null}
    </section>
  );
}

/** Design hub: pick a goal, set the numbers, run, inspect the shape and the verdict. */
export function DesignPage() {
  const [params, setParams] = useSearchParams();
  const chosen = params.get("goal") ?? "";
  // Only the goal changes, so the part that a link named stays chosen.
  const setChosen = (goal: string) =>
    setParams(
      (old) => {
        old.set("goal", goal);
        return old;
      },
      { replace: true },
    );
  const method = METHODS.find((m) => m.cap === chosen);
  return (
    <PageView
      pageId="design"
      lead={
        <>
          <section className="stack">
            <h2>What do you want to do?</h2>
            <div className="grid grid-3">
              {METHODS.map((m) => (
                <button
                  key={m.cap}
                  type="button"
                  className={`card cap-card goal-card ${chosen === m.cap ? "card-featured" : ""}`}
                  aria-pressed={chosen === m.cap}
                  onClick={() => setChosen(m.cap)}
                >
                  <h3>{m.title}</h3>
                  <span className="muted">{m.detail}</span>
                  <span className="row spread">
                    <CostChip cost={m.cost} />
                    <span className="goal-action">{chosen === m.cap ? "Selected" : "Choose"}</span>
                  </span>
                </button>
              ))}
            </div>
            {method?.own ? <method.own key={method.cap} /> : method ? <Method key={method.cap} method={method} /> : (
              <EmptyState title="Choose a goal" detail="Each option runs in the background and shows the result here." />
            )}
          </section>
          <CandidatesSection />
          <PastDesigns />
        </>
      }
    />
  );
}
