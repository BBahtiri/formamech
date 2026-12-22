import { Link } from "react-router-dom";
import { Card, EmptyState, EpistemicBanner, Stat, StatusBadge } from "../kit";
import { capabilityLabel } from "../lib/labels";
import { useJobs, usePages, useProject } from "../lib/queries";
import { pageStates } from "../lib/projectState";
import { GuidedStart } from "../components/GuidedStart";
import { jobTone } from "./Jobs";

export function Home() {
  const project = useProject().data;
  const pages = usePages().data ?? [];
  const jobs = useJobs().data ?? [];
  const next = project?.next_action;
  const states = pageStates(project);
  const stale = project?.stale_results.length ?? 0;
  // A project that starts from a robot does not need the sample part: its next step is on the Robotics page.
  const guided = project && project.results.length === 0 && next?.page !== "robotics";

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">Project</span>
        <h1>{project?.name ?? "Loading…"}</h1>
      </div>

      <div className="grid grid-4">
        <Card>
          <Stat label="parts" value={project?.previews.length ?? "–"} />
        </Card>
        <Card>
          <Stat
            label="analysis results"
            value={project?.results.length ?? "–"}
            hint={stale > 0 ? `${stale} older than the geometry` : undefined}
          />
        </Card>
        <Card>
          <Stat label="surrogate bundles" value={project?.bundles.length ?? "–"} />
        </Card>
        <Card>
          <Stat label="receipts" value={project?.receipts.length ?? "–"} />
        </Card>
      </div>

      {guided ? <GuidedStart project={project} /> : null}

      {next && !guided ? (
        <EmptyState
          title={`Next: ${next.title}`}
          detail={next.detail}
          action={
            <Link to={`/p/${next.page}`} className="btn btn-primary">
              Go to {pages.find((p) => p.id === next.page)?.title ?? next.page}
            </Link>
          }
        />
      ) : null}

      <section className="stack">
        <h2>Where the project stands</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Stage</th>
              <th>Page</th>
              <th>In this project</th>
            </tr>
          </thead>
          <tbody>
            {pages.map((p) => {
              const state = states.get(p.id);
              const isNext = next?.page === p.id;
              return (
                <tr key={p.id}>
                  <td className="muted">{p.group}</td>
                  <td>
                    <Link to={`/p/${p.id}`}>{p.title}</Link>
                  </td>
                  <td>
                    {state ? `${state.count} ${state.noun}` : <span className="muted">Nothing yet</span>}
                    {p.id === "analysis" && stale > 0 ? (
                      <>
                        {" "}
                        <StatusBadge tone="fallback">{stale} stale</StatusBadge>
                      </>
                    ) : null}
                    {isNext ? (
                      <>
                        {" "}
                        <StatusBadge tone="running">next</StatusBadge>
                      </>
                    ) : null}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      <section className="stack">
        <h2>Recent jobs</h2>
        {jobs.length === 0 ? (
          <p className="muted">No jobs yet. Long runs such as training and FEM solves appear here.</p>
        ) : (
          <div className="stack">
            {jobs.slice(0, 5).map((j) => (
              <Link key={j.id} to={`/jobs/${j.id}`} className="card row spread">
                <span>{capabilityLabel(j.capability)}</span>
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
