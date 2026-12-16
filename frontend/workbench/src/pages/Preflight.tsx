import { Card, EmptyState, Spinner, StatusBadge } from "../kit";
import { describeAccelerator } from "../lib/accelerator";
import { useDoctor } from "../lib/queries";

export function Preflight() {
  const { data, error } = useDoctor();
  if (error) return <EmptyState title="Preflight failed" detail={String(error)} />;
  if (!data) return <Spinner />;
  return (
    <>
      <div className="page-head">
        <h1>Preflight</h1>
        <p className="muted">
          Optional components some capabilities need. A missing one is explained here instead of failing deep
          inside a run.
          {describeAccelerator(data)}
        </p>
      </div>
      <div className="stack">
        {data.checks.map((c) => (
          <Card key={c.id}>
            <div className="row spread">
              <div className="stack" style={{ gap: 4 }}>
                <h2 className="h-card">{c.label}</h2>
                <span className="muted">Licence: {c.license}</span>
                {c.detail ? <span className="muted">{c.detail}</span> : null}
                {c.fix ? <code>{c.fix}</code> : null}
              </div>
              <StatusBadge tone={c.ok ? "ok" : "fallback"}>{c.ok ? "installed" : c.detail ? "cannot load" : "missing"}</StatusBadge>
            </div>
          </Card>
        ))}
      </div>
    </>
  );
}
