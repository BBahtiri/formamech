import { Link } from "react-router-dom";
import type { Envelope, Project } from "../api/types";
import { Bar, Stat } from "../kit";
import { useBrief, workspaceOfResult } from "../lib/brief";
import { forCycles, limitOf } from "../lib/loadCycles";
import { formatNumber } from "../lib/run";

/**
 * Puts the peak stress of a solve next to the allowable stress and safety factor the user stated in the
 * design brief, so the engineer reads pass or fail instead of doing the sum by hand. It compares numbers
 * only; it does not certify the part (Certify does that against held-out loads).
 */
export function Utilisation({ env, project }: { env: Envelope; project: Project | undefined }) {
  const r = env.result as Record<string, unknown> | null;
  const peak = r && typeof r.peak_von_mises_mpa === "number" ? r.peak_von_mises_mpa : null;
  const resultPath = env.artifact_paths.find((p) => p.includes("results_3d")) ?? env.artifact_paths[0] ?? null;
  const workspace = resultPath ? workspaceOfResult(resultPath) : null;
  const brief = useBrief(project, workspace);
  if (!env.ok || peak === null || r?.converged === false) return null;

  if (!brief.data) {
    if (brief.isLoading) return null;
    return (
      <p className="muted">
        No allowable stress stated for this part yet, so the peak stress cannot be judged.{" "}
        <Link to="/p/geometry">State the material and safety factor</Link>
      </p>
    );
  }

  const allowable = limitOf(brief.data);
  const target = brief.data.safety_factor_target;
  const limit = allowable / target;
  const achieved = peak > 0 ? allowable / peak : Number.POSITIVE_INFINITY;
  const meets = achieved >= target;
  const tone = meets ? "ok" : peak <= allowable ? "warn" : "bad";
  const verdict = meets
    ? `Meets the safety factor target of ${formatNumber(target)}.`
    : peak <= allowable
      ? `Below the safety factor target of ${formatNumber(target)}, but under the allowable stress.`
      : "Above the allowable stress.";

  return (
    <section className="stack utilisation" aria-label="Stress against the allowable">
      <div className="grid grid-3">
        <Stat label="Utilisation (peak / allowable)" value={`${formatNumber((peak / allowable) * 100)} %`} />
        <Stat
          label={`Achieved safety factor (target ${formatNumber(target)})`}
          value={Number.isFinite(achieved) ? formatNumber(achieved) : "–"}
        />
        <Stat label={`Allowable von Mises (MPa)${forCycles(brief.data.load_cycles)}, ${brief.data.material.name}`} value={formatNumber(allowable)} />
      </div>
      <Bar
        label="Peak von Mises"
        value={peak}
        max={Math.max(allowable, peak) * 1.1}
        display={`${formatNumber(peak)} MPa`}
        tone={tone}
        marker={{ at: limit, label: `limit ${formatNumber(limit)} MPa (allowable / ${formatNumber(target)})` }}
      />
      <p className={meets ? "muted" : undefined}>
        {verdict} Compared with the brief saved for this part; a numerical check, not a certification.
      </p>
    </section>
  );
}
