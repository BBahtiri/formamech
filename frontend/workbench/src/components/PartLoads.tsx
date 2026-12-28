import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, CostChip, Spinner } from "../kit";
import {
  CALIBRATE_PART,
  PREDICT_PART,
  askedLoads,
  direction,
  percent,
  quickAnswers,
  totalForce,
  type AnsweredLoads,
  type QuickAnswers,
} from "../lib/partLoads";
import { METHOD_NAMES } from "../lib/methodChoice";
import { formatNumber } from "../lib/run";
import { ResultView } from "../pages/ResultView";
import { BandChecks } from "./BandChecks";
import { CapabilityTool } from "./CapabilityTool";
import { JobCard } from "./JobCard";
import { PartSection, Slider } from "./PartSection";
import { CalibrationResult, PartAnswersResult } from "./PartAnswers";

/** Sliders for a load that the bands hold for, its answer at once, and a solve where there is none. */
function TryLoads({ part, known }: { part: string; known: QuickAnswers }) {
  const qc = useQueryClient();
  const [range, setRange] = useState(known.range);
  useEffect(() => setRange(known.range), [known.range]);
  const [scale, setScale] = useState(1);
  const [tilt, setTilt] = useState<[number, number]>([0, 0]);
  const [env, setEnv] = useState<Envelope | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const here = part === "." ? {} : { workspace_dir: part };
  const one = askedLoads(scale, tilt, { ...range, scale: null });
  const attempt = async (what: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    setJobId(null);
    try {
      await what();
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };
  const ask = () =>
    attempt(async () => {
      const said = await api.invoke(PREDICT_PART, { ...here, loads: askedLoads(scale, tilt, range), mode: "fast" }, false);
      setEnv(said);
      const now = (said.result as unknown as AnsweredLoads | null)?.range;
      if (said.ok && now) setRange(now);
      for (const k of ["session", "project", "runs"]) void qc.invalidateQueries({ queryKey: [k] });
    });
  const solve = (more: Record<string, unknown>) =>
    attempt(async () => {
      setEnv(null);
      const job = await api.submitJob(PREDICT_PART, { ...here, loads: one, ...more }, false);
      void qc.invalidateQueries({ queryKey: ["jobs"] });
      setJobId(job.id);
    });

  const answers = env?.ok ? (env.result as unknown as AnsweredLoads) : null;
  const open = answers?.loads[0]?.answered_by === "nobody";
  const [from, to] = range.scale ?? [scale, scale];
  const force = totalForce(range.forces_n);
  const { quantities, coverage, confidence, test_loads } = known.bands;
  return (
    <Card>
      <div className="stack">
        <p className="muted">
          Peak stress within ± {percent(quantities.peak_von_mises_mpa ?? 0)} and displacement within ±{" "}
          {percent(quantities.max_displacement_mm ?? 0)} of the solver, for {percent(coverage)} of loads with{" "}
          {percent(confidence)} confidence. Measured on {test_loads} loads. Answered by{" "}
          {(METHOD_NAMES[known.method] ?? known.method).toLowerCase()}.
        </p>
        <BandChecks part={part} of="other_loads" bandsSha={known.bands.bands_sha256} />
        {range.scale ? (
          <div className="grid grid-3">
            <Slider
              label="Size of the load"
              shown={`${formatNumber(scale)} × (${formatNumber(scale * force)} N)`}
              from={from}
              to={to}
              value={scale}
              onChange={setScale}
            />
            {range.tilts.map((t, i) =>
              t.up_to_deg ? (
                <Slider
                  key={direction(t.towards)}
                  label={`Tilt towards ${direction(t.towards)}`}
                  shown={`${formatNumber(tilt[i] ?? 0)}°`}
                  from={-t.up_to_deg}
                  to={t.up_to_deg}
                  value={tilt[i] ?? 0}
                  onChange={(v) => setTilt((was) => (i === 0 ? [v, was[1]] : [was[0], v]))}
                />
              ) : null,
            )}
          </div>
        ) : (
          <div className="banner" role="note">
            The loads of the part have changed in a way that was not learned. Teach the solver the part again.
          </div>
        )}
        <div className="row">
          <Button variant="primary" disabled={busy} onClick={() => void ask()}>
            Show the answer
          </Button>
          <Button disabled={busy} onClick={() => void solve({ find_largest_load: true })}>
            Find the largest safe load
          </Button>
          <CostChip cost="SOLVER_ORACLE" />
          {busy ? <Spinner label="Answering" /> : null}
        </div>
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {open ? (
          <div className="row">
            <Button onClick={() => void solve({ mode: "exact" })} disabled={busy}>
              Solve this load with FEM
            </Button>
            <CostChip cost="SOLVER_ORACLE" />
          </div>
        ) : null}
        {answers ? <PartAnswersResult result={answers} version={env?.receipt_sha256 ?? undefined} /> : null}
        {env ? <ResultView env={env} /> : null}
        {jobId ? (
          <JobCard
            jobId={jobId}
            renderResult={(e) => (e.ok ? <PartAnswersResult result={e.result} version={jobId} /> : null)}
          />
        ) : null}
      </div>
    </Card>
  );
}

/** What other loads do to the project's part, at once, once its error bands are measured. */
export function PartLoads() {
  return (
    <PartSection
      id="part-loads"
      title="Try other loads on your part"
      queryKey="part-answers"
      read={quickAnswers}
      ask={(part, known) => <TryLoads part={part} known={known} />}
      again="Measure the error bands again"
      prepare={(workspace) => (
        <CapabilityTool
          capability={CALIBRATE_PART}
          title="Get your part ready for quick answers"
          intro={
            <p>
              First teach the solver the part, above. This step then solves it under loads that the model has not
              seen, and measures how far the answers are apart. From then on a new load is answered in about a second,
              with an error band, and a load the band does not hold for goes to the solver.
            </p>
          }
          initial={workspace}
          runLabel="Measure the error bands"
          view={(result) => <CalibrationResult result={result} />}
        />
      )}
    />
  );
}
