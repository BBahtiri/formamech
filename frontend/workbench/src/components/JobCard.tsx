import { type ReactNode, useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { Envelope } from "../api/types";
import { Card, Spinner, StatusBadge } from "../kit";
import { isTerminal, refreshProjectViews, useJob } from "../lib/queries";
import { jobTone } from "../pages/Jobs";
import { ResultView } from "../pages/ResultView";

/** Inline tracker for a background job started from a page. */
export function JobCard({
  jobId,
  renderResult,
}: {
  jobId: string;
  renderResult?: (env: Envelope) => ReactNode;
}) {
  const qc = useQueryClient();
  const { data: job } = useJob(jobId);
  const done = job !== undefined && isTerminal(job.state);
  // A finished job changed the project; refresh what is derived from it right away.
  useEffect(() => {
    if (done) refreshProjectViews(qc);
  }, [done, qc]);
  if (!job) return <Spinner />;
  return (
    <div className="stack">
      <Card>
        <div className="row spread">
          <div className="row">
            <span className="mono">{job.capability}</span>
            <StatusBadge tone={jobTone(job.state)}>{job.state.toLowerCase()}</StatusBadge>
            {!done ? <Spinner label="Working" /> : null}
          </div>
          <Link to={`/jobs/${job.id}`} className="muted">
            Open log
          </Link>
        </div>
        {job.error ? <p className="muted">{job.error}</p> : null}
      </Card>
      {done && job.result ? (
        <>
          {renderResult?.(job.result)}
          <ResultView env={job.result} />
        </>
      ) : null}
    </div>
  );
}
