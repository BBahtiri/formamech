import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { ParametricQualification } from "../api/types";
import { Button, StatusBadge } from "../kit";
import { useCapability } from "../lib/queries";
import { independenceNote, solverName } from "../lib/referenceSolver";
import { JobCard } from "./JobCard";
import { ReferenceSolverNote } from "./ReferenceSolverNote";

const percent = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}%`);

/**
 * What a parametric surrogate has earned, read from the qualification.json that
 * `surrogate.qualify_parametric_3d` writes beside the bundle. A report that names
 * a different bundle hash is ignored, so a copied file can never lend its claim.
 */
export function useQualification(dir: string, bundleHash: string) {
  return useQuery({
    queryKey: ["qualification", dir, bundleHash],
    enabled: dir !== "" && bundleHash !== "",
    retry: false,
    queryFn: async (): Promise<ParametricQualification | null> => {
      try {
        const q = await api.artifactJson<ParametricQualification>(`${dir}/qualification.json`);
        return q.bundle_hash === bundleHash ? q : null;
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
  });
}

export function claimOf(q: ParametricQualification | null | undefined): string {
  return q?.passed ? q.granted_claim_level : "NOT_VERIFIED";
}

export function ClaimBadge({ claim }: { claim: string }) {
  return <StatusBadge tone={claim === "HOLDOUT_VERIFIED" ? "heldout" : "unverified"}>{claim.replace(/_/g, " ").toLowerCase()}</StatusBadge>;
}

function Result({ q }: { q: ParametricQualification }) {
  const claim = claimOf(q);
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row">
        <ClaimBadge claim={claim} />
        <span>
          {q.passed
            ? `Mean error ${percent(q.mean_displacement_rel_l2)} on ${q.holdout_count} unseen designs`
            : q.mean_displacement_rel_l2 == null
              ? "A held-out design could not be evaluated"
              : `Mean error ${percent(q.mean_displacement_rel_l2)} on ${q.holdout_count} unseen designs`}
          {q.mean_error_limit != null ? `, limit ${percent(q.mean_error_limit)}` : ""}.
        </span>
      </div>
      <PeakStressLine q={q} />
      <span className="muted">
        Out-of-range designs refused: {percent(q.ood_refusal_rate)} of {q.ood_probe_count} probes.
        {q.passed ? "" : ` ${q.reason}`}
      </span>
      <span className="muted" data-testid="claim-solver">
        {q.reference_solver
          ? `Checked against ${solverName(q.reference_solver)}. ${independenceNote(q.reference_solver)}`
          : "Checked against the built-in FEM (this report was written before the solver was recorded)."}
      </span>
      <span className="muted">
        This is numerical agreement with that solver on designs inside the trained range. It is not experimental
        validation.
      </span>
    </div>
  );
}

/**
 * The peak stress error on the same held-out designs. Qualification always
 * measures it; it decides the pass only when a limit was set, and the line says
 * which, so a pass on the displacement field is not read as a pass on stress.
 */
function PeakStressLine({ q }: { q: ParametricQualification }) {
  const e = q.physical_unit_errors?.quadrature_peak_von_mises_mpa;
  if (!e) return null;
  const limit = q.peak_stress_error_limit;
  return (
    <span className="muted" data-testid="peak-stress-error">
      Peak von Mises stress (Gauss points): mean error <span className="mono">{percent(e.mean_rel_error)}</span>, worst{" "}
      <span className="mono">{percent(e.max_rel_error)}</span> (<span className="mono">{e.max_abs_error.toPrecision(3)} {e.unit}</span>)
      on {e.sample_count} designs.{" "}
      {limit != null
        ? `Gated: the worst error must stay within ${percent(limit)}.`
        : "Measured only: the claim rests on the displacement field, not on stress."}
    </span>
  );
}

/** Verification status of a parametric surrogate, with a form to qualify it. */
export function BundleQualification({
  dir,
  bundleHash,
  allowQualify = true,
}: {
  dir: string;
  bundleHash: string;
  allowQualify?: boolean;
}) {
  const qc = useQueryClient();
  const { data: q, isLoading } = useQualification(dir, bundleHash);
  const { data: cap } = useCapability("surrogate.qualify_parametric_3d");
  const [holdoutText, setHoldoutText] = useState("3");
  // Typed freely, clamped to what the capability accepts (1 to 8) when used.
  const holdout = Math.min(8, Math.max(1, Math.round(Number(holdoutText)) || 1));
  const [limit, setLimit] = useState(0.25);
  // 0: the peak stress is measured and reported but does not decide the pass.
  const [stressLimit, setStressLimit] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const start = async () => {
    setError(null);
    try {
      const job = await api.submitJob(
        "surrogate.qualify_parametric_3d",
        {
          bundle_dir: dir,
          holdout_count: holdout,
          max_mean_displacement_rel_l2: limit,
          ...(stressLimit > 0 ? { max_peak_stress_rel_error: stressLimit } : {}),
        },
        false,
      );
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };

  if (isLoading) return null;
  return (
    <div className="stack" style={{ borderTop: "1px solid var(--hairline)", paddingTop: 12 }}>
      <span className="eyebrow">Verification</span>
      {q ? (
        <Result q={q} />
      ) : (
        <p className="muted">
          Not qualified yet, so predictions carry no verified claim. Qualifying solves a few unseen designs with
          FEM, compares them with the surrogate, and checks that out-of-range designs are refused.
        </p>
      )}
      {allowQualify && cap ? (
        <details>
          <summary>{q ? "Qualify again" : "Qualify this surrogate"}</summary>
          <div className="stack" style={{ marginTop: 8 }}>
            <div className="row">
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Unseen designs (one FEM solve each)</span>
                <input
                  type="number"
                  aria-label="Unseen designs"
                  min={1}
                  max={8}
                  value={holdoutText}
                  onChange={(e) => setHoldoutText(e.target.value)}
                />
              </label>
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Accept up to this mean error</span>
                <select
                  aria-label="Error limit"
                  value={limit}
                  onChange={(e) => setLimit(Number(e.target.value))}
                >
                  <option value={0.1}>10%</option>
                  <option value={0.25}>25% (default)</option>
                  <option value={0.5}>50% (relaxed)</option>
                </select>
              </label>
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Worst peak-stress error</span>
                <select
                  aria-label="Peak stress limit"
                  value={stressLimit}
                  onChange={(e) => setStressLimit(Number(e.target.value))}
                >
                  <option value={0}>Report only (default)</option>
                  <option value={0.1}>Gate at 10%</option>
                  <option value={0.25}>Gate at 25%</option>
                  <option value={0.5}>Gate at 50%</option>
                </select>
              </label>
            </div>
            <div className="row">
              <Button variant="secondary" onClick={() => void start()}>
                Start qualification
              </Button>
              <span className="muted">Runs as a background job and spends {holdout} FEM solve{holdout === 1 ? "" : "s"}.</span>
            </div>
            <ReferenceSolverNote />
            {error ? (
              <div className="banner" role="alert">
                {error}
              </div>
            ) : null}
            {jobId ? <JobCard jobId={jobId} /> : null}
          </div>
        </details>
      ) : null}
      {!allowQualify && !q ? (
        <span className="muted">
          Qualify it on the <Link to="/p/surrogate">Surrogate page</Link> to give the export a verified claim.
        </span>
      ) : null}
    </div>
  );
}
