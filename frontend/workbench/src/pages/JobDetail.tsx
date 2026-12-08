import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { api, streamJob } from "../api/client";
import { Button, Card, EmptyState, Spinner, StatusBadge } from "../kit";
import { jobTone } from "./Jobs";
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
          <StatusBadge tone={jobTone(job.state)}>{job.state.toLowerCase()}</StatusBadge>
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
        {job.error ? <p className="muted">{job.error}</p> : null}
      </div>
      {job.result ? <ResultView env={job.result} /> : null}
      <Card>
        <div className="stack">
          <span className="eyebrow">Log</span>
          <pre className="json">{log || (active ? "Waiting for output…" : "No log output.")}</pre>
        </div>
      </Card>
    </>
  );
}
