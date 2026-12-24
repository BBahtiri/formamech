import { useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { BriefRow, RankingDoc } from "../api/types";
import { Button, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import { planCandidates } from "../lib/candidates";
import { useCapability, useProject, useSession } from "../lib/queries";
import { CandidatesResult } from "./CandidatesResult";
import { CapabilityTool } from "./CapabilityTool";
import { JobCard } from "./JobCard";

/** Empty for "choose it for me", else a positive number, or null when it is neither. */
export function optionalNumber(text: string): number | undefined | null {
  if (text.trim() === "") return undefined;
  const value = Number(text);
  return Number.isFinite(value) && value > 0 ? value : null;
}

const view = (r: unknown) => <CandidatesResult doc={r as RankingDoc} />;

interface Props {
  capability: string;
  /** What happens to a part, for someone who has no brief yet. */
  needsBrief: string;
  intro: (brief: BriefRow) => ReactNode;
  children: (brief: BriefRow) => ReactNode;
  /** Arguments besides the workspace, or null while a field cannot be used. */
  args: (brief: BriefRow) => Record<string, unknown> | null;
  /** Versions that are checked besides the part itself. */
  versions: number;
  runLabel: string;
  /** Which versions a session with too few solves checks first. */
  first: string;
  moreOptions: string;
}

/**
 * New versions of the person's own part, made in its CAD file and each checked against the brief. The one that is taken
 * over is an ordinary part of the project again.
 */
export function MakeVersions({ capability, needsBrief, intro, children, args, versions, runLabel, first, moreOptions }: Props) {
  const project = useProject().data;
  const cap = useCapability(capability).data;
  const session = useSession().data;
  const qc = useQueryClient();
  const [params] = useSearchParams();
  const [workspace, setWorkspace] = useState(params.get("part") ?? "");
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!project || !cap) return <Spinner />;
  const briefs = (project.briefs ?? []).filter((b) => b.status === "present");
  const brief = briefs.find((b) => b.workspace === workspace) ?? briefs[0];
  if (!brief) {
    return (
      <EmptyState
        title="State the supports and loads first"
        detail={`Import your STEP file on Geometry, then say which faces are held, which are loaded and what the part is made of. ${needsBrief}`}
        action={<Link to="/p/geometry">Open Geometry</Link>}
      />
    );
  }
  const asked = args(brief);
  const plan = planCandidates({ includeCurrent: true, familyCounts: {}, steps: versions, heldOut: true });
  const solves = 1 + plan.solves + plan.leaderSolves;
  const remaining = session?.snapshot.metadata.fem_solves_remaining;

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const job = await api.submitJob(capability, { workspace_dir: brief.workspace, ...asked }, false);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <p className="muted">
        {intro(brief)} <Link to="/p/geometry">Change the brief</Link>
      </p>
      {briefs.length > 1 ? (
        <label className="row muted" style={{ gap: 8 }}>
          Part
          <select style={{ width: "auto" }} value={brief.workspace} onChange={(e) => setWorkspace(e.target.value)}>
            {briefs.map((b) => (
              <option key={b.workspace} value={b.workspace}>
                {b.workspace}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {children(brief)}
      <div className="row">
        <Button variant="primary" disabled={busy || asked === null} onClick={() => void run()}>
          {runLabel}
        </Button>
        {busy ? <Spinner label="Starting" /> : null}
        <CostChip cost={cap.cost_class} />
        <span className="muted" role="status">
          {plan.candidates} parts to check, about {solves} exact solves
          {remaining !== undefined ? `, ${remaining} left in this session` : ""}
        </span>
      </div>
      {remaining !== undefined && solves > remaining ? (
        <div className="banner" role="note">
          That is more exact solves than this session has left. The run checks as many versions as it can, {first} first,
          and lists the rest as not run.
        </div>
      ) : null}
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
      {jobId ? <JobCard jobId={jobId} renderResult={(e) => (e.ok && e.result ? view(e.result) : null)} /> : null}
      <details>
        <summary className="muted" style={{ cursor: "pointer" }}>
          More options: {moreOptions}
        </summary>
        <CapabilityTool
          capability={capability}
          title="All options"
          intro="Every setting of this step. Leave a field empty to let it be chosen for your part."
          initial={{ workspace_dir: brief.workspace }}
          runLabel="Run with these options"
          view={view}
        />
      </details>
      <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner>
    </div>
  );
}
