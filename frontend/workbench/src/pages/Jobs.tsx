import { Link } from "react-router-dom";
import type { JobState } from "../api/types";
import { EmptyState, StatusBadge, type Tone } from "../kit";
import { useJobs } from "../lib/queries";

export function jobTone(state: JobState): Tone {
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

export function Jobs() {
  const jobs = useJobs().data ?? [];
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
              <th>Capability</th>
              <th>State</th>
              <th>Created</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((j) => (
              <tr key={j.id}>
                <td>
                  <Link to={`/jobs/${j.id}`} className="mono">
                    {j.capability}
                  </Link>
                </td>
                <td>
                  <StatusBadge tone={jobTone(j.state)}>{j.state.toLowerCase()}</StatusBadge>
                </td>
                <td className="muted mono">{j.created_at}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
