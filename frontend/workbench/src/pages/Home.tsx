import { Link } from "react-router-dom";
import { Button, Card, EmptyState, EpistemicBanner, Stat, StatusBadge } from "../kit";
import { useCapabilities, useJobs, usePages, useProject } from "../lib/queries";
import { GuidedStart } from "../components/GuidedStart";
import { jobTone } from "./Jobs";

export function Home() {
  const project = useProject().data;
  const caps = useCapabilities().data ?? [];
  const pages = usePages().data ?? [];
  const jobs = useJobs().data ?? [];
  const counts = new Map<string, number>();
  for (const c of caps) if (c.page) counts.set(c.page, (counts.get(c.page) ?? 0) + 1);
  const next = project?.next_action;

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">Project</span>
        <h1>{project?.name ?? "Loading…"}</h1>
      </div>

      <div className="grid grid-4">
        <Card>
          <Stat label="geometry files" value={project?.geometry.length ?? "–"} />
        </Card>
        <Card>
          <Stat label="surrogate bundles" value={project?.bundles.length ?? "–"} />
        </Card>
        <Card>
          <Stat label="receipts" value={project?.receipts.length ?? "–"} />
        </Card>
        <Card>
          <Stat label="capabilities" value={caps.length || "–"} />
        </Card>
      </div>

      {project && project.results.length === 0 ? <GuidedStart project={project} /> : null}

      {next && !(project && project.results.length === 0) ? (
        <EmptyState
          title={`Next: ${next.title}`}
          detail={next.detail}
          action={
            <Link to={`/p/${next.page}`}>
              <Button variant="primary">Go to {pages.find((p) => p.id === next.page)?.title ?? next.page}</Button>
            </Link>
          }
        />
      ) : null}

      <section className="stack">
        <h2>Where things live</h2>
        <div className="grid grid-3">
          {pages.map((p) => (
            <Link key={p.id} to={`/p/${p.id}`} className="card cap-card">
              <span className="eyebrow">{p.group}</span>
              <h3>{p.title}</h3>
              <span className="muted">{counts.get(p.id) ?? 0} {counts.get(p.id) === 1 ? "capability" : "capabilities"}</span>
            </Link>
          ))}
        </div>
      </section>

      <section className="stack">
        <h2>Recent jobs</h2>
        {jobs.length === 0 ? (
          <p className="muted">No jobs yet. Long runs such as training and FEM solves appear here.</p>
        ) : (
          <div className="stack">
            {jobs.slice(0, 5).map((j) => (
              <Link key={j.id} to={`/jobs/${j.id}`} className="card row spread">
                <span className="mono">{j.capability}</span>
                <StatusBadge tone={jobTone(j.state)}>{j.state.toLowerCase()}</StatusBadge>
              </Link>
            ))}
          </div>
        )}
      </section>

      <EpistemicBanner>
        Numerical verification against the declared discrete FEM model only, unless an experimental ASME
        V&amp;V 10 dossier is attached.
      </EpistemicBanner>
    </>
  );
}
