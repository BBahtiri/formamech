import { Link, useParams } from "react-router-dom";
import { CostChip, EmptyState } from "../kit";
import { useCapabilities, usePages } from "../lib/queries";
import type { CapabilitySummary } from "../api/types";

export function CapabilityCard({ cap }: { cap: CapabilitySummary }) {
  return (
    <Link to={`/c/${encodeURIComponent(cap.name)}`} className="card cap-card">
      <span className="name">{cap.name}</span>
      <span className="muted">{cap.summary}</span>
      <span className="row">
        <CostChip cost={cap.cost_class} />
        {cap.tags.slice(0, 3).map((t) => (
          <span key={t} className="chip">
            {t}
          </span>
        ))}
      </span>
    </Link>
  );
}

export function PageView() {
  const { pageId = "" } = useParams();
  const page = usePages().data?.find((p) => p.id === pageId);
  const caps = (useCapabilities().data ?? []).filter((c) => c.page === pageId);

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">{page?.group}</span>
        <h1>{page?.title ?? pageId}</h1>
        <p className="muted">
          Every capability here is runnable from a form generated from its schema, and calls the same code as
          the CLI and the MCP server.
        </p>
      </div>
      {caps.length === 0 ? (
        <EmptyState title="Nothing here yet" detail="No capabilities are registered for this page." />
      ) : (
        <div className="grid grid-3">
          {caps.map((c) => (
            <CapabilityCard key={c.name} cap={c} />
          ))}
        </div>
      )}
    </>
  );
}
