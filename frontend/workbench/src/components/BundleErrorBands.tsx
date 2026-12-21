import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { ParametricErrorBands } from "../api/types";
import { Button, StatusBadge } from "../kit";
import { useCapability } from "../lib/queries";
import { independenceNote, solverName } from "../lib/referenceSolver";
import { JobCard } from "./JobCard";
import { ReferenceSolverNote } from "./ReferenceSolverNote";

const percent = (x: number) => `${Number((x * 100).toPrecision(3))}%`;

/** The smallest calibration count that gives a finite band at this coverage. */
export function minimumDesigns(coverage: number): number {
  return Math.ceil(coverage / (1 - coverage) - 1e-9);
}

/**
 * The error bands of a parametric surrogate, read from the error_bands.json that
 * `surrogate.calibrate_bands_3d` writes beside the bundle. A file that names a
 * different bundle hash is ignored. (The server also checks the file's own hash
 * before it serves bands with a prediction.)
 */
export function useErrorBands(dir: string, bundleHash: string) {
  return useQuery({
    queryKey: ["error-bands", dir, bundleHash],
    enabled: dir !== "" && bundleHash !== "",
    retry: false,
    queryFn: async (): Promise<ParametricErrorBands | null> => {
      try {
        const b = await api.artifactJson<ParametricErrorBands>(`${dir}/error_bands.json`);
        return b.bundle_hash === bundleHash ? b : null;
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
  });
}

export function BandsSummary({ b }: { b: ParametricErrorBands }) {
  const vm = b.field_bands.von_mises_mpa;
  const u = b.field_bands.displacement_mm;
  return (
    <div className="stack" style={{ gap: 6 }} data-testid="error-bands-summary">
      <div className="row">
        <StatusBadge tone="heldout">bands calibrated</StatusBadge>
        <span>
          {percent(b.nominal_coverage)} of answers within the bands, from {b.design_count} designs solved with FEM.
        </span>
      </div>
      {vm ? (
        <span className="muted">
          Whole von Mises field: every node within <span className="mono">±{percent(vm.fraction_of_peak)}</span> of the
          predicted peak stress.
        </span>
      ) : null}
      {u ? (
        <span className="muted">
          Whole displacement field: every node within <span className="mono">±{percent(u.fraction_of_peak)}</span> of the
          predicted largest displacement.
        </span>
      ) : null}
      {b.refused_design_count > 0 ? (
        <span className="muted">
          {b.refused_design_count} drawn design{b.refused_design_count === 1 ? " was" : "s were"} refused by the surrogate and
          replaced: the bands describe the answers it gives.
        </span>
      ) : null}
      <span className="muted">
        {b.reference_solver
          ? `Compared with ${solverName(b.reference_solver)}. ${independenceNote(b.reference_solver)}`
          : "Compared with the built-in FEM."}{" "}
        The coverage holds on average over designs drawn inside the trained range. This is numerical agreement with FEM, not
        experimental validation.
      </span>
    </div>
  );
}

/** Calibrated error bands of a parametric surrogate, with a form to calibrate them. */
export function BundleErrorBands({
  dir,
  bundleHash,
  allowRun = true,
}: {
  dir: string;
  bundleHash: string;
  allowRun?: boolean;
}) {
  const qc = useQueryClient();
  const { data: b, isLoading } = useErrorBands(dir, bundleHash);
  const { data: cap } = useCapability("surrogate.calibrate_bands_3d");
  const [coverage, setCoverage] = useState(0.9);
  const [designsText, setDesignsText] = useState("19");
  const designs = Math.min(64, Math.max(2, Math.round(Number(designsText)) || 2));
  const needed = minimumDesigns(coverage);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const start = async () => {
    setError(null);
    try {
      const job = await api.submitJob(
        "surrogate.calibrate_bands_3d",
        { bundle_dir: dir, design_count: designs, coverage },
        false,
      );
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };

  if (isLoading) return null;
  if (!b && !allowRun) return null;
  return (
    <div className="stack" style={{ borderTop: "1px solid var(--hairline)", paddingTop: 12 }}>
      <span className="eyebrow">Error bands</span>
      {b ? (
        <BandsSummary b={b} />
      ) : (
        <p className="muted">
          No error bands yet, so a fast prediction says nothing about how far it may be from FEM. Calibrating solves fresh
          designs with FEM and gives every later prediction a band for the peak stress, the largest displacement and the
          whole stress field.
        </p>
      )}
      {allowRun && cap ? (
        <details>
          <summary>{b ? "Calibrate again" : "Calibrate error bands"}</summary>
          <div className="stack" style={{ marginTop: 8 }}>
            <div className="row">
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Coverage</span>
                <select aria-label="Coverage" value={coverage} onChange={(e) => setCoverage(Number(e.target.value))}>
                  <option value={0.8}>80%</option>
                  <option value={0.9}>90% (default)</option>
                  <option value={0.95}>95%</option>
                </select>
              </label>
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Fresh designs (one FEM solve each)</span>
                <input
                  type="number"
                  aria-label="Fresh designs"
                  min={2}
                  max={64}
                  value={designsText}
                  onChange={(e) => setDesignsText(e.target.value)}
                />
              </label>
            </div>
            {designs < needed ? (
              <div className="banner" role="note">
                {percent(coverage)} coverage needs at least {needed} designs; with {designs} the band would be unbounded and
                the calibration is refused.
              </div>
            ) : null}
            <div className="row">
              <Button variant="secondary" onClick={() => void start()} disabled={designs < needed}>
                Start calibration
              </Button>
              <span className="muted">
                Runs as a background job and spends {designs} FEM solve{designs === 1 ? "" : "s"}.
              </span>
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
    </div>
  );
}
