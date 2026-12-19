import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError, api } from "../api/client";
import type { ParametricBundle, ParametricRedTeam } from "../api/types";
import { Button, CostChip } from "../kit";
import { useCapability, useJob } from "../lib/queries";
import { useParametricBundles } from "../lib/bundles";
import { isRedTeamReport, MAX_EXTRA_DESIGNS, retrainArgs, retrainDesigns, retrainSolves } from "../lib/redTeam";
import { JobCard } from "./JobCard";
import { ReferenceSolverNote } from "./ReferenceSolverNote";

import { Result } from "./RedTeamResult";

/** The refusal of a 3D training run that stopped in time and kept its progress. */
const TRAINING_STOPPED = "TRAINING_STOPPED_AT_TIME_LIMIT";

export { ProbeChart } from "./RedTeamChart";

/**
 * The red-team search of a parametric surrogate, read from the red_team.json that
 * `surrogate.red_team_3d` writes beside the bundle. A report that names a
 * different bundle hash is ignored; a missing one is null; one that cannot be
 * read is an error, never "not searched", because its fences are then unknown.
 */
export function useRedTeam(dir: string, bundleHash: string) {
  return useQuery({
    queryKey: ["red-team", dir, bundleHash],
    enabled: dir !== "" && bundleHash !== "",
    retry: false,
    queryFn: async (): Promise<ParametricRedTeam | null> => {
      try {
        const d = await api.artifactJson<unknown>(`${dir}/red_team.json`);
        if (!isRedTeamReport(d)) throw new Error("red_team.json is not a red-team report");
        const report = d as ParametricRedTeam;
        return report.bundle_hash === bundleHash ? report : null;
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
  });
}


/** Try to break a parametric surrogate with a budget of FEM solves, and show what was found. */
export function BundleRedTeam({
  dir,
  bundleHash,
  manifest,
  allowRun = true,
  onInspect,
}: {
  dir: string;
  bundleHash: string;
  manifest?: ParametricBundle;
  allowRun?: boolean;
  onInspect?: (parameters: Record<string, number>) => void;
}) {
  const qc = useQueryClient();
  const { data: d, isLoading, error: readError } = useRedTeam(dir, bundleHash);
  const existing = useParametricBundles().bundles.map((b) => b.dir);
  const { data: cap } = useCapability("surrogate.red_team_3d");
  const { data: trainCap } = useCapability("surrogate.train_parametric_3d");
  const [budgetText, setBudgetText] = useState("12");
  const budget = Math.min(64, Math.max(1, Math.round(Number(budgetText)) || 1));
  const [tolText, setTolText] = useState("25");
  const tol = Math.min(1000, Math.max(0.1, Number(tolText) || 25)) / 100;
  const [jobId, setJobId] = useState<string | null>(null);
  const [retrainJob, setRetrainJob] = useState<string | null>(null);
  // A retrain that stopped before the per-call time limit kept its progress; running
  // it again with the same arguments continues it.
  const { data: retrainRun } = useJob(retrainJob);
  const retrainStopped = retrainRun?.result?.error_code === TRAINING_STOPPED;
  const [error, setError] = useState<string | null>(null);

  const submit = async (capability: string, args: Record<string, unknown>, set: (id: string) => void) => {
    setError(null);
    try {
      const job = await api.submitJob(capability, args, false);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      set(job.id);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    }
  };

  const start = () =>
    submit(
      "surrogate.red_team_3d",
      {
        bundle_dir: dir,
        fem_budget: budget,
        max_field_error: tol,
        max_peak_stress_error: tol,
        max_displacement_error: tol,
      },
      setJobId,
    );
  const plan = d ? retrainDesigns(d.counterexamples, manifest?.extra_designs ?? []) : null;
  const solves = plan && manifest ? retrainSolves(manifest, plan.designs) : 0;
  const retrain = () =>
    plan ? submit("surrogate.train_parametric_3d", retrainArgs(dir, plan.designs, existing), setRetrainJob) : Promise.resolve();

  if (isLoading) return null;
  // Read-only views (the FMU export) show nothing when no search was run.
  if (!d && !readError && !allowRun) return null;
  const n = d?.counterexamples.length ?? 0;
  const used = plan?.added ?? 0;
  return (
    <div className="stack" style={{ borderTop: "1px solid var(--hairline)", paddingTop: 12 }}>
      <span className="eyebrow">Red team</span>
      {readError ? (
        <div className="banner" role="alert">
          red_team.json beside this surrogate could not be read ({readError.message}). Its fences are unknown, so the server
          treats every prediction of this surrogate as not verified until the file is restored or removed on purpose.
        </div>
      ) : d ? (
        <Result d={d} onInspect={onInspect} />
      ) : (
        <p className="muted">
          Not searched yet. Qualification checks a few random designs, which shows the typical error. The red team looks for the
          worst one on purpose: it screens many designs with the surrogate alone, then spends a fixed number of FEM solves where
          the surrogate is most likely wrong, and fences off any region where FEM proves it wrong.
        </p>
      )}
      {allowRun && d && n > 0 && manifest && trainCap && used > 0 ? (
        <div className="stack" style={{ gap: 6 }}>
          <div className="row">
            <Button variant="secondary" disabled={retrainJob !== null && !retrainStopped} onClick={() => void retrain()}>
              {retrainStopped
                ? "Continue training"
                : n > used
                  ? `Retrain with the ${used} worst of ${n} counterexamples`
                  : `Retrain with the ${n} counterexample${n === 1 ? "" : "s"}`}
            </Button>
            <CostChip cost={trainCap.cost_class} />
            <span className="muted mono">
              {solves > 0 ? `${solves} FEM solve${solves === 1 ? "" : "s"}` : "no FEM solves"}
            </span>
          </div>
          <span className="muted">
            Trains a new surrogate beside this one like for like: the same material, mesh, load, network, precision, sampled
            designs and training settings, plus these designs
            {manifest.extra_designs?.length ? " and the ones it was already given" : ""}
            {plan && plan.dropped ? ` (${plan.dropped} left out: one run takes at most ${MAX_EXTRA_DESIGNS} added designs)` : ""}.
            {solves > 0 ? " It trains against exact FEM, one solve per training design." : ""} Qualify and search it again
            to lift the fences.
          </span>
          {retrainStopped ? (
            <span className="muted" data-testid="retrain-stopped">
              Training stopped before the per-call time limit and kept its progress; only the work that ran was charged.
              Continue training picks up where it stopped and gives the same surrogate as one uninterrupted run.
            </span>
          ) : null}
          {retrainJob ? <JobCard jobId={retrainJob} /> : null}
        </div>
      ) : null}
      {allowRun && cap ? (
        <details>
          <summary>{d ? "Search again" : "Try to break it"}</summary>
          <div className="stack" style={{ marginTop: 8 }}>
            <div className="row">
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">FEM budget (solves)</span>
                <input
                  type="number"
                  aria-label="FEM budget in solves"
                  min={1}
                  max={64}
                  value={budgetText}
                  onChange={(e) => setBudgetText(e.target.value)}
                />
              </label>
              <label className="stack" style={{ gap: 4 }}>
                <span className="muted">Tolerance (%)</span>
                <input
                  type="number"
                  aria-label="Tolerance in percent"
                  min={0.1}
                  max={1000}
                  step={1}
                  value={tolText}
                  onChange={(e) => setTolText(e.target.value)}
                />
              </label>
            </div>
            <div className="row">
              <Button variant="secondary" onClick={() => void start()}>
                Start red team
              </Button>
              <CostChip cost={cap.cost_class} />
              <span className="muted">
                Runs as a background job and spends at most {budget} FEM solve{budget === 1 ? "" : "s"}, charged as they run. A
                search that would pass the per-call time limit stops early and continues when you search again. The same
                tolerance applies to the displacement field, the peak stress and the largest displacement.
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
