import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { RankingDoc } from "../api/types";
import { Button, CostChip, EmptyState, EpistemicBanner, Spinner } from "../kit";
import { planCandidates } from "../lib/candidates";
import { useCapability, useProject, useSession } from "../lib/queries";
import { CandidatesResult } from "./CandidatesResult";
import { CapabilityTool } from "./CapabilityTool";
import { JobCard } from "./JobCard";

const REDUCTIONS = [10, 20, 30, 40, 50, 60];

/** Empty for "choose it for me", else a positive number, or null when it is neither. */
function optional(text: string): number | undefined | null {
  if (text.trim() === "") return undefined;
  const value = Number(text);
  return Number.isFinite(value) && value > 0 ? value : null;
}

const view = (r: unknown) => <CandidatesResult doc={r as RankingDoc} />;

/**
 * Pockets in the person's own part: the walls that carry the least are cut through in the CAD file, and every version
 * is checked against the brief. The one that is taken over is an ordinary part of the project again.
 */
export function LightenPart() {
  const project = useProject().data;
  const cap = useCapability("design.lighten_part_3d").data;
  const session = useSession().data;
  const qc = useQueryClient();
  const [workspace, setWorkspace] = useState("");
  const [reductions, setReductions] = useState<number[]>([10, 20, 30, 40]);
  const [wall, setWall] = useState("");
  const [cutter, setCutter] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!project || !cap) return <Spinner />;
  const briefs = (project.briefs ?? []).filter((b) => b.status === "present");
  const chosen = briefs.find((b) => b.workspace === workspace) ?? briefs[0];
  if (!chosen) {
    return (
      <EmptyState
        title="State the supports and loads first"
        detail="Import your STEP file on Geometry, then say which faces are held, which are loaded and what the part is made of. Pockets are cut where that load needs the least material."
        action={<Link to="/p/geometry">Open Geometry</Link>}
      />
    );
  }
  const minWall = optional(wall);
  const radius = optional(cutter);
  const plan = planCandidates({ includeCurrent: true, familyCounts: {}, steps: reductions.length, heldOut: true });
  const solves = 1 + plan.solves + plan.leaderSolves;
  const remaining = session?.snapshot.metadata.fem_solves_remaining;

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const args = {
        workspace_dir: chosen.workspace,
        reductions_pct: reductions,
        ...(minWall ? { min_wall_mm: minWall } : {}),
        ...(radius ? { cutter_radius_mm: radius } : {}),
      };
      const job = await api.submitJob("design.lighten_part_3d", args, false);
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
        Cuts pockets through the flat walls of your part where your loads need the least material, and writes each version
        as a STEP file. Held and loaded faces, holes and the rim of every wall stay as they are. Each version then gets
        the same exact check as on Certify, so you see how light the part can get and still meet its safety factor of{" "}
        {chosen.safety_factor_target ?? "the brief"}. <Link to="/p/geometry">Change the brief</Link>
      </p>
      {briefs.length > 1 ? (
        <label className="row muted" style={{ gap: 8 }}>
          Part
          <select style={{ width: "auto" }} value={chosen.workspace} onChange={(e) => setWorkspace(e.target.value)}>
            {briefs.map((b) => (
              <option key={b.workspace} value={b.workspace}>
                {b.workspace}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      <fieldset className="stack" style={{ border: 0, padding: 0, margin: 0 }}>
        <legend className="eyebrow">How much lighter</legend>
        <div className="row">
          {REDUCTIONS.map((r) => (
            <button
              key={r}
              type="button"
              className={`chip ${reductions.includes(r) ? "chip-active" : ""}`}
              aria-pressed={reductions.includes(r)}
              onClick={() =>
                setReductions((old) => (old.includes(r) ? old.filter((o) => o !== r) : [...old, r].sort((a, b) => a - b)))
              }
            >
              {r} %
            </button>
          ))}
        </div>
      </fieldset>
      <div className="row">
        <label className="row muted" style={{ gap: 8 }}>
          Thinnest wall that stays (mm)
          <input type="number" min={0.2} step="any" value={wall} placeholder="by its size" onChange={(e) => setWall(e.target.value)} style={{ width: 130 }} />
        </label>
        <label className="row muted" style={{ gap: 8 }}>
          Cutter radius (mm)
          <input type="number" min={0.1} step="any" value={cutter} placeholder="to fit" onChange={(e) => setCutter(e.target.value)} style={{ width: 130 }} />
        </label>
      </div>
      <div className="row">
        <Button variant="primary" disabled={busy || reductions.length === 0 || minWall === null || radius === null} onClick={() => void run()}>
          Lighten the part
        </Button>
        {busy ? <Spinner label="Starting" /> : null}
        <CostChip cost="SOLVER_ORACLE" />
        <span className="muted" role="status">
          {plan.candidates} parts to check, about {solves} exact solves
          {remaining !== undefined ? `, ${remaining} left in this session` : ""}
        </span>
      </div>
      {remaining !== undefined && solves > remaining ? (
        <div className="banner" role="note">
          That is more exact solves than this session has left. The run checks as many versions as it can, the heaviest
          first, and lists the rest as not run.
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
          More options: faces to keep, directions, mesh size, held-out loads, dry run
        </summary>
        <CapabilityTool
          capability="design.lighten_part_3d"
          title="All options"
          intro="Every setting of this step. Leave a field empty to let it be chosen for your part."
          initial={{ workspace_dir: chosen.workspace }}
          runLabel="Run with these options"
          view={view}
        />
      </details>
      <EpistemicBanner>{cap.epistemic_scope}</EpistemicBanner>
    </div>
  );
}
