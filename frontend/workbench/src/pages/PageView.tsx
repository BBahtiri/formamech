import type { ReactNode } from "react";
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

export function CapabilityGrid({ pageId }: { pageId: string }) {
  const caps = (useCapabilities().data ?? []).filter((c) => c.page === pageId);
  if (caps.length === 0) {
    return <EmptyState title="Nothing here yet" detail="No capabilities are registered for this page." />;
  }
  return (
    <div className="grid grid-3">
      {caps.map((c) => (
        <CapabilityCard key={c.name} cap={c} />
      ))}
    </div>
  );
}

/** Generic page: title plus every capability the page owns. */
export function PageView({
  pageId: forced,
  lead,
  embedded = false,
}: {
  pageId?: string;
  lead?: ReactNode;
  embedded?: boolean;
}) {
  const params = useParams();
  const pageId = forced ?? params.pageId ?? "";
  const page = usePages().data?.find((p) => p.id === pageId);
  if (embedded) return <CapabilityGrid pageId={pageId} />;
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
      {lead}
      <CapabilityGrid pageId={pageId} />
    </>
  );
}
