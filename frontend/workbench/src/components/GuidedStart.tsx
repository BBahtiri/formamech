import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { Project } from "../api/types";
import { Button, Card, StatusBadge } from "../kit";
import { JobCard } from "./JobCard";

export interface GuidedStep {
  id: "part" | "analysis";
  title: string;
  detail: string;
  done: boolean;
}

/** The two steps to a first result, with progress read from the project itself. */
export function guidedSteps(project: Pick<Project, "geometry" | "results">): GuidedStep[] {
  return [
    {
      id: "part",
      title: "Add a part",
      detail: "A sample block is the quickest start. You can bring your own STEP file later.",
      done: project.geometry.length > 0,
    },
    {
      id: "analysis",
      title: "Run a stress analysis",
      detail: "Loads the part and shows where it is stressed. It runs in the background.",
      done: project.results.length > 0,
    },
  ];
}

/** Shown on Home until the first analysis exists: the shortest path from nothing to a result. */
export function GuidedStart({ project }: { project: Project }) {
  const steps = guidedSteps(project);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const current = steps.findIndex((s) => !s.done);

  const sample = async () => {
    setBusy(true);
    setError(null);
    try {
      const job = await api.submitJob("cad.generate_sample_3d", { template: "box", mesh_size_mm: 8 }, false);
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card featured>
      <div className="stack">
        <div className="row spread">
          <h2 style={{ margin: 0 }}>Your first result</h2>
          <span className="muted">
            {steps.filter((s) => s.done).length} of {steps.length} done
          </span>
        </div>
        <ol className="stack" style={{ gap: 12, margin: 0, padding: 0, listStyle: "none" }}>
          {steps.map((s, i) => (
            <li key={s.id} className="row spread" aria-current={i === current ? "step" : undefined}>
              <span className="row" style={{ gap: 10, alignItems: "flex-start", flexWrap: "nowrap" }}>
                <StatusBadge tone={s.done ? "ok" : i === current ? "heldout" : "neutral"}>
                  {s.done ? "done" : `step ${i + 1}`}
                </StatusBadge>
                <span className="stack" style={{ gap: 2 }}>
                  <strong>{s.title}</strong>
                  <span className="muted">{s.detail}</span>
                </span>
              </span>
              {i === current ? (
                s.id === "part" ? (
                  <Button variant="primary" disabled={busy || jobId !== null} onClick={() => void sample()}>
                    Use a sample block
                  </Button>
                ) : (
                  <Link to="/p/analysis?physics=fem.solve_3d_solid">
                    <Button variant="primary">Open Analysis</Button>
                  </Link>
                )
              ) : null}
            </li>
          ))}
        </ol>
        <p className="muted">
          Afterwards, Certify shows the audit trail and what the result does and does not prove.
        </p>
        {error ? (
          <div className="banner" role="alert" style={{ borderLeftColor: "var(--danger)" }}>
            {error}
          </div>
        ) : null}
        {jobId ? <JobCard jobId={jobId} /> : null}
      </div>
    </Card>
  );
}
