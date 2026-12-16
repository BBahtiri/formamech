import { Command } from "cmdk";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { useNavigate } from "react-router-dom";
import { Kbd } from "../kit";
import { useCapabilities, usePages } from "../lib/queries";

const OPEN_EVENT = "formamech:open-palette";

/** Opens the command palette from anywhere, for example the Search button in the top bar. */
export function openPalette() {
  window.dispatchEvent(new Event(OPEN_EVENT));
}

/**
 * Ctrl/Cmd+K: jump to any page or capability. A modal dialog: focus moves into it, Tab stays
 * inside it, Escape closes it, and focus returns to the control that opened it.
 */
export function Palette() {
  const [open, setOpen] = useState(false);
  const navigate = useNavigate();
  const pages = usePages().data ?? [];
  const caps = useCapabilities().data ?? [];
  const opener = useRef<HTMLElement | null>(null);
  const dialog = useRef<HTMLDivElement>(null);

  const show = () => {
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setOpen(true);
  };
  const close = (restore = true) => {
    setOpen(false);
    if (restore) queueMicrotask(() => opener.current?.focus());
  };

  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((o) => {
          if (!o) opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
          else queueMicrotask(() => opener.current?.focus());
          return !o;
        });
      }
    };
    const onOpen = () => show();
    window.addEventListener("keydown", onKey);
    window.addEventListener(OPEN_EVENT, onOpen);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener(OPEN_EVENT, onOpen);
    };
  }, []);

  const go = (to: string) => {
    close(false);
    navigate(to);
  };

  // Keep keyboard focus inside the dialog; the list is driven by the arrow keys from the input.
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      close();
      return;
    }
    if (e.key !== "Tab") return;
    const focusable = dialog.current?.querySelectorAll<HTMLElement>("input, button, [href], [tabindex]:not([tabindex='-1'])");
    if (!focusable || focusable.length === 0) return;
    const first = focusable[0] as HTMLElement;
    const last = focusable[focusable.length - 1] as HTMLElement;
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  };

  if (!open) return null;
  return (
    <div className="palette-overlay" onMouseDown={() => close()}>
      <div
        ref={dialog}
        className="palette"
        role="dialog"
        aria-modal="true"
        aria-label="Search pages and capabilities"
        onMouseDown={(e) => e.stopPropagation()}
        onKeyDown={onKeyDown}
      >
        <Command label="Command palette">
          <Command.Input autoFocus placeholder="Search pages and capabilities…" />
          <Command.List>
            <Command.Empty>
              <p className="muted palette-empty">Nothing matches.</p>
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
        <div className="row palette-foot">
          <Kbd>↑↓</Kbd> <span className="muted">move</span> <Kbd>↵</Kbd> <span className="muted">open</span>{" "}
          <Kbd>esc</Kbd> <span className="muted">close</span>
        </div>
      </div>
    </div>
  );
}
