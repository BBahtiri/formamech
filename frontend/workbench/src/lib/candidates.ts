import type { CandidateRankBy, CandidateRow, CandidateVerdict, PeakStatus, ProjectFile } from "../api/types";

export interface FamilyChoice {
  id: string;
  label: string;
  detail: string;
}

/** The parametric families the harness can draw variants from (cad.parametric_3d_sample uses the same ids). */
export const FAMILIES: FamilyChoice[] = [
  { id: "parametric-holed-block", label: "Holed block", detail: "A block with a through-hole" },
  { id: "parametric-l-bracket", label: "L-bracket", detail: "An L-shaped bracket with a through-hole" },
  { id: "parametric-mounting-lug", label: "Mounting lug", detail: "A base plate with a bored lug" },
];

export const RANK_BY: { id: CandidateRankBy; label: string }[] = [
  { id: "lightest", label: "Lightest part that passes" },
  { id: "safety_factor", label: "Highest safety factor" },
  { id: "sf_per_volume", label: "Safety factor per volume" },
];

export const MAX_CANDIDATES = 16;

export interface CandidatePlan {
  /** Parts that will be checked: the current one, the variants, the STEP files. */
  candidates: number;
  /** Exact solves they cost: one each, or three each with the held-out loads. */
  solves: number;
  /** The leader is then checked again, with its peak stress followed onto two finer meshes or more. */
  leaderSolves: number;
}

export function planCandidates(opts: {
  includeCurrent: boolean;
  familyCounts: Record<string, number>;
  steps: number;
  heldOut: boolean;
}): CandidatePlan {
  const variants = Object.values(opts.familyCounts).reduce((a, b) => a + Math.max(0, Math.floor(b)), 0);
  const candidates = (opts.includeCurrent ? 1 : 0) + variants + opts.steps;
  const each = opts.heldOut ? 3 : 1;
  return { candidates, solves: candidates * each, leaderSolves: candidates === 0 ? 0 : each + 2 };
}

/** The arguments of design.rank_candidates_3d for what the form says; families with no variants are left out. */
export function rankArguments(opts: {
  workspace: string;
  includeCurrent: boolean;
  familyCounts: Record<string, number>;
  stepPaths: string[];
  heldOut: boolean;
  rankBy: CandidateRankBy;
  meshSizeMm: number;
}): Record<string, unknown> {
  return {
    workspace_dir: opts.workspace,
    include_current: opts.includeCurrent,
    families: FAMILIES.filter((f) => (opts.familyCounts[f.id] ?? 0) > 0).map((f) => ({
      family: f.id,
      count: Math.floor(opts.familyCounts[f.id] ?? 0),
    })),
    step_paths: opts.stepPaths,
    held_out: opts.heldOut,
    rank_by: opts.rankBy,
    mesh_size_mm: opts.meshSizeMm,
    max_candidates: MAX_CANDIDATES,
  };
}

/** STEP files to offer as candidates: the project's own, not the variants this feature wrote. */
export function candidateStepFiles(files: ProjectFile[]): ProjectFile[] {
  return files.filter((f) => !/(^|\/)candidates_3d\//.test(f.path));
}

export const CANDIDATE_VERDICT_LABEL: Record<CandidateVerdict, string> = {
  PASS: "passes",
  NEAR_MISS: "near miss",
  UNPROVEN: "unproven",
  FAIL: "fails",
  REFUSED: "refused",
  UNMATCHED: "no matching face",
  SKIPPED: "not run",
};

export const isChecked = (c: CandidateRow): boolean =>
  c.verdict === "PASS" || c.verdict === "NEAR_MISS" || c.verdict === "UNPROVEN" || c.verdict === "FAIL";

/** What a safety factor in the ranking rests on: only the leaders are followed onto finer meshes. */
export function peakText(status: PeakStatus | undefined): string {
  switch (status) {
    case "HOLDS":
      return "holds on finer meshes";
    case "STILL_CHANGES":
      return "still changes on finer meshes";
    default:
      return "on its own mesh";
  }
}

/** Share of faces that are planes, cylinders or cones, as a whole percentage. */
export function analyticPercent(ratio: number | null): string {
  return ratio === null ? "-" : `${Math.round(ratio * 100)}%`;
}

/** "holed-block-3d-s1-v000" with its parameters, for the small print under the name. */
export function parameterText(c: CandidateRow): string {
  const entries = Object.entries(c.parameters);
  if (entries.length === 0) return "";
  return entries.map(([k, v]) => `${k} ${Number(v.toPrecision(3))}`).join(" · ");
}

/** A short sentence for the yield of a run: how many exact solves it took to find one certified part. */
export function yieldText(certified: number, solves: number): string {
  if (solves === 0) return "no solves were run";
  if (certified === 0) return `no part passed in ${solves} exact solves`;
  const per = solves / certified;
  return `1 certified part per ${Number(per.toPrecision(3))} exact solve${per === 1 ? "" : "s"}`;
}
