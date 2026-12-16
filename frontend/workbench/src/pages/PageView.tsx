import type { ReactNode } from "react";
import { Link, useParams } from "react-router-dom";
import { CostChip, EmptyState } from "../kit";
import { capabilityLabel } from "../lib/labels";
import { useCapabilities, usePages } from "../lib/queries";
import type { CapabilitySummary } from "../api/types";

/** What each page is for, in the user's terms. */
const SUBTITLES: Record<string, string> = {
  material: "Say what the part is made of: pick a handbook value, or identify a material from your own measurements.",
  surrogate: "Train a fast model on your part's FEM results, then use it for new designs with a receipt for every answer.",
  design: "Lighten, reshape or rebuild a part, then check each candidate with exact FEM against your brief.",
  validate: "Compare the model with test data and choose the reference solver your accuracy claims are made against.",
  certify: "Check the part against its brief, keep an intact audit trail, and record the engineer's sign-off.",
  robotics: "Use the part's physics in control: soft-robot analyses, safety filters and co-simulation.",
  bushing:
    "Rubber-metal bushings end to end: build one, calibrate its twin on component tests, check it on runs it did not see, and export the material.",
  deliver: "Hand the results over: fields for ParaView, surrogates as FMU, materials as UMAT, links for robot simulators.",
  discover: "What this installation can do, for people and for agents.",
};

export function CapabilityCard({ cap }: { cap: CapabilitySummary }) {
  return (
    <Link to={`/c/${encodeURIComponent(cap.name)}`} className="card cap-card">
      <span className="cap-title">{capabilityLabel(cap.name)}</span>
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

/**
 * Every capability of a page, folded away. The page's own sections cover the usual tasks; this is for
 * the rest, and for people who know the capability they want.
 */
export function AdvancedCapabilities({ pageId }: { pageId: string }) {
  const page = usePages().data?.find((p) => p.id === pageId);
  const count = (useCapabilities().data ?? []).filter((c) => c.page === pageId).length;
  return (
    <details className="advanced">
      <summary>
        Advanced: all {count} {page?.title.toLowerCase() ?? pageId} capabilities
      </summary>
      <CapabilityGrid pageId={pageId} />
    </details>
  );
}

/** Generic page: title, what it is for, the page's own sections, then every capability it owns. */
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
          {SUBTITLES[pageId] ?? "Every capability on this page runs from a form, with the same code as the CLI and the MCP server."}
        </p>
      </div>
      {lead}
      {lead ? <AdvancedCapabilities pageId={pageId} /> : <CapabilityGrid pageId={pageId} />}
    </>
  );
}
