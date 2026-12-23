import { Link } from "react-router-dom";
import type { Job } from "../api/types";
import { EmptyState, StatusBadge, type Tone } from "../kit";
import { capabilityLabel, formatDuration, formatTime } from "../lib/labels";
import { useCapabilities, useJobs, usePages } from "../lib/queries";

function jobTone(state: Job["state"]): Tone {
  switch (state) {
    case "SUCCEEDED":
      return "ok";
    case "RUNNING":
    case "PENDING":
      return "running";
    case "REFUSED":
    case "FAILED":
      return "refused";
    default:
      return "neutral";
  }
}

/** The state of a job in one badge. A solve that ran to its end without a solution did not succeed. */
export function JobBadge({ job }: { job: Job }) {
  if (job.state === "SUCCEEDED" && job.error_code) {
    return <StatusBadge tone="fallback">{job.error_code === "LOAD_PATH_INCOMPLETE" ? "solved in part" : "did not converge"}</StatusBadge>;
  }
  return <StatusBadge tone={jobTone(job.state)}>{job.state.toLowerCase()}</StatusBadge>;
}

export function Jobs() {
  const jobs = useJobs().data ?? [];
  const pages = usePages().data ?? [];
  // Each job links back to the page that owns its capability, where its result is used.
  const pageOf = new Map((useCapabilities().data ?? []).map((c) => [c.name, c.page] as const));
  return (
    <>
      <div className="page-head">
        <h1>Jobs</h1>
        <p className="muted">
          Training and FEM runs execute in the background and one at a time, so the audit ledger stays a valid
          hash chain.
        </p>
      </div>
      {jobs.length === 0 ? (
        <EmptyState title="No jobs yet" detail="Start a training or solver capability and it will appear here." />
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Run</th>
              <th>State</th>
              <th>Started</th>
              <th>Took</th>
              <th>Where</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((j) => (
              <tr key={j.id}>
                <td>
                  <Link to={`/jobs/${j.id}`}>{capabilityLabel(j.capability)}</Link>
                  <div className="muted mono job-cap">{j.capability}</div>
                </td>
                <td>
                  <JobBadge job={j} />
                </td>
                <td className="muted mono">{formatTime(j.started_at ?? j.created_at)}</td>
                <td className="muted mono">{formatDuration(j.started_at, j.finished_at)}</td>
                <td>
                  {pageOf.get(j.capability) ? (
                    <Link to={`/p/${pageOf.get(j.capability)}`} className="muted">
                      {pages.find((p) => p.id === pageOf.get(j.capability))?.title ?? pageOf.get(j.capability)}
                    </Link>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
