import { useState } from "react";
import { useCapabilities } from "../lib/queries";
import { CapabilityCard } from "./PageView";

export function AllCapabilities() {
  const caps = useCapabilities().data ?? [];
  const [q, setQ] = useState("");
  const needle = q.trim().toLowerCase();
  const shown = needle
    ? caps.filter(
        (c) =>
          c.name.toLowerCase().includes(needle) ||
          c.summary.toLowerCase().includes(needle) ||
          c.tags.some((t) => t.toLowerCase().includes(needle)),
      )
    : caps;
  return (
    <>
      <div className="page-head">
        <h1>All capabilities</h1>
        <p className="muted">{caps.length} registered. Nothing in FormaMech is out of reach of this page.</p>
      </div>
      <input
        aria-label="Filter capabilities"
        placeholder="Filter by name, summary or tag"
        value={q}
        onChange={(e) => setQ(e.target.value)}
      />
      <div className="grid grid-3">
        {shown.map((c) => (
          <CapabilityCard key={c.name} cap={c} />
        ))}
      </div>
    </>
  );
}
