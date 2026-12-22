import { type ReactNode, useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import type { Envelope, Job } from "../api/types";
import { Card, Spinner } from "../kit";
import { isTerminal, refreshProjectViews, useJob } from "../lib/queries";
import { useJobRetry } from "../lib/retry";
import { JobBadge } from "../pages/Jobs";
import { ResultView } from "../pages/ResultView";
import { capabilityLabel } from "../lib/labels";

/** Inline tracker for a background job started from a page. */
export function JobCard({
  jobId,
  renderResult,
  onRetry,
}: {
  jobId: string;
  renderResult?: (env: Envelope) => ReactNode;
  /** Takes over a run started again from a stopped solve; without it the job's own page opens. */
  onRetry?: (job: Job, suggested: Record<string, unknown>) => void;
}) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const { data: job } = useJob(jobId);
  const retry = useJobRetry(job, onRetry ?? ((next) => navigate(`/jobs/${next.id}`)));
  const done = job !== undefined && isTerminal(job.state);
  // A finished job changed the project; refresh what is derived from it right away.
  useEffect(() => {
    if (done) refreshProjectViews(qc);
  }, [done, qc]);
  if (!job) return <Spinner />;
  // A finished run with a result is shown once, by the result card; the tracker is only for the wait
  // (or for a job that ended without a result).
  if (done && job.result) {
    return (
      <ResultView env={job.result} logHref={`/jobs/${job.id}`} onRetry={retry}>
        {renderResult?.(job.result)}
      </ResultView>
    );
  }
  return (
    <Card>
      <div className="row spread">
        <div className="row">
          <span>{capabilityLabel(job.capability)}</span>
          <JobBadge job={job} />
          {!done ? <Spinner label="Working" /> : null}
        </div>
        <Link to={`/jobs/${job.id}`} className="muted">
          Open log
        </Link>
      </div>
      {job.error ? <p className="muted">{job.error}</p> : null}
    </Card>
  );
}
