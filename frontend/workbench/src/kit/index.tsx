import { useId, type ButtonHTMLAttributes, type KeyboardEvent, type ReactNode } from "react";

type ButtonVariant = "primary" | "secondary" | "tertiary";

export function Button({
  variant = "secondary",
  className = "",
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant }) {
  return <button className={`btn btn-${variant} ${className}`.trim()} {...rest} />;
}

export function Card({
  featured = false,
  className = "",
  children,
}: {
  featured?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={`card ${featured ? "card-featured" : ""} ${className}`.trim()}>{children}</div>
  );
}

/** Trust states map to verification tiers; colour carries meaning only here. */
export type Tone =
  | "ok"
  | "certified"
  | "heldout"
  | "fallback"
  | "refused"
  | "unverified"
  | "running"
  | "neutral";

export function StatusBadge({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="stat">
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
      {hint ? <span className="stat-label">{hint}</span> : null}
    </div>
  );
}

/** One sentence and exactly one next action. */
export function EmptyState({
  title,
  detail,
  action,
}: {
  title: string;
  detail?: string;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <h2>{title}</h2>
      {detail ? <p className="muted">{detail}</p> : null}
      {action}
    </div>
  );
}

const COST_LABEL: Record<string, string> = {
  ZERO_SOLVE: "no solve",
  SURROGATE: "surrogate",
  SOLVER_ORACLE: "FEM solve",
  TRAINING_JOB: "training job",
};

/** Shows what running a capability costs, before the user runs it. */
export function CostChip({ cost }: { cost: string }) {
  return (
    <span className={`chip chip-cost-${cost}`} title={`Cost class: ${cost}`}>
      {COST_LABEL[cost] ?? cost}
    </span>
  );
}

export function EpistemicBanner({ children }: { children: ReactNode }) {
  return (
    <div className="banner" role="note">
      <span className="eyebrow">Scope</span>
      <span>{children}</span>
    </div>
  );
}

export function ReceiptChip({ sha }: { sha: string | null | undefined }) {
  if (!sha) return null;
  return (
    <span className="chip" title={sha}>
      receipt {sha.slice(0, 12)}
    </span>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return <span className="spinner" role="status" aria-label={label} />;
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="kbd">{children}</kbd>;
}

/** Horizontal comparison bar. Use it for a value against a limit, never as decoration. */
export function Bar({
  label,
  value,
  max,
  display,
  tone = "neutral",
  marker,
}: {
  label: string;
  value: number;
  max: number;
  display: string;
  tone?: "neutral" | "ok" | "warn" | "bad";
  /** A limit drawn as a tick on the track, on the same scale as the value. */
  marker?: { at: number; label: string };
}) {
  const pct = (v: number) => `${Math.max(0, Math.min(100, (v / (max || 1)) * 100))}%`;
  return (
    <div className="bar-row">
      <span className="bar-label">{label}</span>
      <div
        className="bar-track"
        role="img"
        aria-label={`${label}: ${display}${marker ? `, ${marker.label}` : ""}`}
      >
        <div className={`bar-fill bar-${tone}`} style={{ width: pct(value) }} />
        {marker ? <div className="bar-marker" style={{ left: pct(marker.at) }} title={marker.label} /> : null}
      </div>
      <span className="bar-value mono">{display}</span>
    </div>
  );
}

/**
 * A window on one quantity and where the evidence puts it: the window is the outlined band, each value a tick and an
 * interval a filled span. Neutral on purpose; whether the window is met is said by the trust badge next to it.
 */
export function WindowBar({
  label,
  domain,
  min,
  max,
  points = [],
  interval,
  display,
}: {
  label: string;
  /** The axis, in the same unit as the window. */
  domain: [number, number];
  min: number | null;
  max: number | null;
  points?: number[];
  interval?: [number, number] | null;
  display: string;
}) {
  const [d0, d1] = domain;
  const at = (v: number) => Math.max(0, Math.min(100, ((v - d0) / (d1 - d0 || 1)) * 100));
  const w0 = min === null ? 0 : at(min);
  const w1 = max === null ? 100 : at(max);
  return (
    <div className="window-bar">
      <div className="window-track" role="img" aria-label={`${label}: ${display}`}>
        <div className={`window-band ${min === null ? "open-left" : ""} ${max === null ? "open-right" : ""}`.trim()} style={{ left: `${w0}%`, width: `${Math.max(0, w1 - w0)}%` }} />
        {interval ? (
          <div className="window-interval" style={{ left: `${at(interval[0])}%`, width: `${Math.max(0.6, at(interval[1]) - at(interval[0]))}%` }} />
        ) : null}
        {points.map((p, i) => (
          <div key={i} className="window-point" style={{ left: `${at(p)}%` }} />
        ))}
      </div>
      <span className="window-value mono">{display}</span>
    </div>
  );
}

/**
 * Tabs with the keyboard behaviour people expect: one tab stop for the list, arrow keys and Home/End
 * move between tabs, and the panel is labelled by the selected tab.
 */
export function Tabs<T extends string>({
  label,
  tabs,
  value,
  onChange,
  children,
}: {
  label: string;
  tabs: readonly { id: T; label: string }[];
  value: T;
  onChange: (id: T) => void;
  children: ReactNode;
}) {
  const base = useId();
  const tabId = (id: string) => `${base}-tab-${id}`;
  const panelId = `${base}-panel`;
  const move = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const last = tabs.length - 1;
    const target =
      e.key === "ArrowRight" ? (index + 1) % tabs.length
      : e.key === "ArrowLeft" ? (index + last) % tabs.length
      : e.key === "Home" ? 0
      : e.key === "End" ? last
      : null;
    if (target === null) return;
    e.preventDefault();
    const next = tabs[target];
    if (!next) return;
    onChange(next.id);
    document.getElementById(tabId(next.id))?.focus();
  };
  return (
    <>
      <div className="row" role="tablist" aria-label={label}>
        {tabs.map((t, i) => (
          <button
            key={t.id}
            id={tabId(t.id)}
            type="button"
            role="tab"
            aria-selected={t.id === value}
            aria-controls={panelId}
            tabIndex={t.id === value ? 0 : -1}
            className={`chip ${t.id === value ? "chip-active" : ""}`}
            onClick={() => onChange(t.id)}
            onKeyDown={(e) => move(e, i)}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={panelId} aria-labelledby={tabId(value)} className="stack">
        {children}
      </div>
    </>
  );
}
