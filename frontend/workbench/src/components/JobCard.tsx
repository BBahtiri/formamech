import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import type { Envelope } from "../api/types";
import { Card, Spinner, StatusBadge } from "../kit";
import { isTerminal, useJob } from "../lib/queries";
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
  const { data: job } = useJob(jobId);
  if (!job) return <Spinner />;
  const done = isTerminal(job.state);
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
