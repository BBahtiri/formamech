import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, streamJob } from "../api/client";
import { AnalysisResult } from "../components/AnalysisResult";
import { DesignResult } from "../components/DesignResult";
import { BandRecheckResult } from "../components/BandChecks";
import { HeatingAnswersResult, HeatingMapResult } from "../components/HeatingMap";
import { CalibrationResult, PartAnswersResult } from "../components/PartAnswers";
import { TEACH_SOLVER, TaughtSolverResult } from "../components/TaughtSolver";
import { Button, Card, EmptyState, Spinner } from "../kit";
import { RECHECK_BANDS } from "../lib/bandChecks";
import { MAP_HEATING, PREDICT_HEATING } from "../lib/heatingMap";
import { CALIBRATE_PART, PREDICT_PART } from "../lib/partLoads";
import { useJobRetry } from "../lib/retry";
import { JobBadge } from "./Jobs";
import { ResultView } from "./ResultView";

export default function JobDetail() {
  const { jobId = "" } = useParams();
  const qc = useQueryClient();
  const { data: job, error } = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api.job(jobId),
    refetchInterval: (q) =>
      q.state.data && ["SUCCEEDED", "REFUSED", "FAILED", "CANCELLED"].includes(q.state.data.state)
        ? false
        : 1500,
  });
  const [log, setLog] = useState("");
  const navigate = useNavigate();
  const retry = useJobRetry(job, (next) => navigate(`/jobs/${next.id}`));

  useEffect(() => {
    const ctl = new AbortController();
    setLog("");
    streamJob(jobId, () => void qc.invalidateQueries({ queryKey: ["job", jobId] }), (t) => setLog((l) => l + t), ctl.signal).catch(
      () => undefined,
    );
    return () => ctl.abort();
  }, [jobId, qc]);

  if (error) return <EmptyState title="Unknown job" detail={jobId} />;
  if (!job) return <Spinner />;
  const active = job.state === "RUNNING" || job.state === "PENDING";

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">Job</span>
        <h1 className="mono" style={{ fontSize: 22 }}>
          {job.capability}
        </h1>
        <div className="row">
          <JobBadge job={job} />
          {active ? (
            <Button
              onClick={() =>
                void api.cancelJob(job.id).then(() => qc.invalidateQueries({ queryKey: ["job", jobId] }))
              }
            >
              Cancel
            </Button>
          ) : null}
        </div>
        {job.error && !job.result ? <p className="muted">{job.error}</p> : null}
      </div>
      {job.result ? (
        <ResultView env={job.result} onRetry={retry}>
          {/^(fem|multiphysics)\./.test(job.capability) ? <AnalysisResult env={job.result} /> : null}
          {job.capability.startsWith("optimize.") ? <DesignResult env={job.result} /> : null}
          {job.capability === TEACH_SOLVER && job.result.ok ? <TaughtSolverResult result={job.result.result} /> : null}
          {job.capability === CALIBRATE_PART && job.result.ok ? <CalibrationResult result={job.result.result} /> : null}
          {job.capability === PREDICT_PART && job.result.ok ? (
            <PartAnswersResult result={job.result.result} version={job.id} />
          ) : null}
          {job.capability === RECHECK_BANDS && job.result.ok ? <BandRecheckResult result={job.result.result} /> : null}
          {job.capability === MAP_HEATING && job.result.ok ? <HeatingMapResult result={job.result.result} /> : null}
          {job.capability === PREDICT_HEATING && job.result.ok ? (
            <HeatingAnswersResult result={job.result.result} version={job.id} />
          ) : null}
        </ResultView>
      ) : null}
      <Card>
        <div className="stack">
          <span className="eyebrow">Log</span>
          <pre className="json">{log || (active ? "Waiting for output…" : "No log output.")}</pre>
        </div>
      </Card>
    </>
  );
}
