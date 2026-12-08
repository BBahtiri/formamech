import { Command } from "cmdk";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Kbd } from "../kit";
import { useCapabilities, usePages } from "../lib/queries";

/** Ctrl/Cmd+K: jump to any page or capability. */
export function Palette() {
  const [open, setOpen] = useState(false);
  const navigate = useNavigate();
  const pages = usePages().data ?? [];
  const caps = useCapabilities().data ?? [];

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((o) => !o);
      }
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const go = (to: string) => {
    setOpen(false);
    navigate(to);
  };

  if (!open) return null;
  return (
    <div className="palette-overlay" onMouseDown={() => setOpen(false)}>
      <div className="palette" onMouseDown={(e) => e.stopPropagation()}>
        <Command label="Command palette">
          <Command.Input autoFocus placeholder="Search pages and capabilities…" />
          <Command.List>
            <Command.Empty>
              <p className="muted" style={{ padding: 12 }}>
                Nothing matches.
              </p>
            </Command.Empty>
            <Command.Group heading="Pages">
              {pages.map((p) => (
                <Command.Item key={p.id} value={`page ${p.title} ${p.group}`} onSelect={() => go(`/p/${p.id}`)}>
                  <span>{p.title}</span>
                  <span className="muted">{p.group}</span>
                </Command.Item>
              ))}
            </Command.Group>
            <Command.Group heading="Capabilities">
              {caps.map((c) => (
                <Command.Item
                  key={c.name}
                  value={`${c.name} ${c.summary} ${c.tags.join(" ")}`}
                  onSelect={() => go(`/c/${encodeURIComponent(c.name)}`)}
                >
                  <span className="mono">{c.name}</span>
                  <span className="muted">{c.page}</span>
                </Command.Item>
              ))}
            </Command.Group>
          </Command.List>
        </Command>
        <div className="row" style={{ padding: 8, borderTop: "1px solid var(--hairline)" }}>
          <Kbd>↑↓</Kbd> <span className="muted">move</span> <Kbd>↵</Kbd> <span className="muted">open</span>{" "}
          <Kbd>esc</Kbd> <span className="muted">close</span>
        </div>
      </div>
    </div>
  );
}
