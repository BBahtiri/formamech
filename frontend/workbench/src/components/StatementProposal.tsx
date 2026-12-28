import { useQueryClient } from "@tanstack/react-query";
import { useState, type ReactElement } from "react";
import { ApiError, api } from "../api/client";
import { Button, Spinner, StatusBadge, type Tone } from "../kit";
import { LOAD_CYCLES } from "../lib/contract";
import { cyclesText } from "../lib/loadCycles";
import { refreshProjectViews } from "../lib/queries";

export type StatementStatus = "COMPLETE" | "NEEDS_CONFIRMATION" | "INSUFFICIENT";

export interface StatementFinding {
  field: string;
  value: unknown;
  span: [number, number];
  text: string;
  how: "read" | "assumed";
  assumption?: string;
}

export interface StatementResult {
  status: StatementStatus;
  findings: StatementFinding[];
  assumptions: string[];
  questions: string[];
  missing: string[];
  unused_quantities: string[];
  conventions: string;
  proposed_brief: Record<string, unknown> | null;
  draft_brief: Record<string, unknown>;
  /** Windows the part must meet, read from the same words. Absent on servers that predate contracts. */
  proposed_contract?: { requirements: Record<string, unknown>[] } & Record<string, unknown>;
  contract_findings?: StatementFinding[];
  contract_assumptions?: string[];
}

export function isStatementResult(r: unknown): r is StatementResult {
  return typeof r === "object" && r !== null && "status" in r && "findings" in r && "draft_brief" in r;
}

const STATUS: Record<StatementStatus, { label: string; tone: Tone }> = {
  COMPLETE: { label: "read completely", tone: "ok" },
  NEEDS_CONFIRMATION: { label: "check the assumptions", tone: "fallback" },
  INSUFFICIENT: { label: "something is missing", tone: "refused" },
};

const FIELD_LABEL: Record<string, string> = {
  clamped: "Held",
  load: "Load",
  material: "Material",
  youngs_modulus_mpa: "Young's modulus",
  poisson_ratio: "Poisson's ratio",
  allowable_von_mises_mpa: "Allowable stress",
  safety_factor_target: "Safety factor",
  "load_cycles.planned_cycles": "Load cycles",
  "load_cycles.load_ratio": "Lowest load over the highest",
};

const QOI_LABEL: Record<string, [string, string]> = {
  stiffness_n_per_mm: ["Stiffness", "N/mm"],
  max_displacement_mm: ["Largest displacement", "mm"],
  mass_g: ["Mass", "g"],
  safety_factor: ["Safety factor", ""],
  peak_von_mises_mpa: ["Peak von Mises stress", "MPa"],
  cycles_until_crack: ["Life until a crack starts", LOAD_CYCLES],
};

const fieldLabel = (field: string): string =>
  field.startsWith("requirement.") ? `Requirement: ${QOI_LABEL[field.slice(12)]?.[0] ?? field.slice(12)}` : (FIELD_LABEL[field] ?? field);

function windowText(min: unknown, max: unknown, unit: string): string {
  const u = unit ? ` ${unit}` : "";
  const n = (v: unknown) => (unit === LOAD_CYCLES ? cyclesText(Number(v), 6) : String(+Number(v).toPrecision(6)));
  if (typeof min === "number" && typeof max === "number") return `${n(min)} to ${n(max)}${u}`;
  if (typeof min === "number") return `at least ${n(min)}${u}`;
  return `at most ${n(max)}${u}`;
}

function describeValue(f: StatementFinding): string {
  if (f.field.startsWith("requirement.")) {
    const w = f.value as { min?: number | null; max?: number | null };
    return windowText(w.min, w.max, QOI_LABEL[f.field.slice(12)]?.[1] ?? "");
  }
  const v = f.value as Record<string, unknown> | string | number | string[];
  if (f.field === "clamped" && Array.isArray(v)) return v.join(", ");
  if (f.field === "load" && typeof v === "object" && v !== null && !Array.isArray(v)) {
    const face = String(v.face_tag);
    if (Array.isArray(v.force_n)) return `${face}: force (${(v.force_n as number[]).map((x) => +x.toPrecision(6)).join(", ")}) N`;
    return `${face}: pressure ${+Number(v.pressure_mpa).toPrecision(6)} MPa`;
  }
  if (f.field === "load_cycles.planned_cycles") return cyclesText(Number(v), 6);
  if (f.field === "youngs_modulus_mpa" || f.field === "allowable_von_mises_mpa") return `${+Number(v).toPrecision(6)} MPa`;
  return String(v);
}

/** The statement with every span the reader used underlined, so a person sees which words became which value. */
function Highlighted({ text, findings }: { text: string; findings: StatementFinding[] }) {
  const spans = [...findings].sort((a, b) => a.span[0] - b.span[0]);
  const parts: ReactElement[] = [];
  let pos = 0;
  spans.forEach((f, i) => {
    const [s, e] = f.span;
    if (s < pos) return;
    if (s > pos) parts.push(<span key={`t${i}`}>{text.slice(pos, s)}</span>);
    parts.push(
      <mark
        key={`m${i}`}
        title={`${fieldLabel(f.field)}: ${describeValue(f)}`}
        style={{
          background: f.how === "assumed" ? "var(--warning-tint)" : "var(--accent-tint)",
          color: "inherit",
          borderRadius: 3,
          padding: "0 2px",
        }}
      >
        {text.slice(s, e)}
      </mark>,
    );
    pos = e;
  });
  if (pos < text.length) parts.push(<span key="tail">{text.slice(pos)}</span>);
  return <p style={{ margin: 0, lineHeight: 1.7 }}>{parts}</p>;
}

export function StatementResultView({
  text,
  result,
  onUse,
  busy,
}: {
  text: string;
  result: StatementResult;
  onUse?: () => void;
  busy?: boolean;
}) {
  const s = STATUS[result.status];
  const contract = result.proposed_contract?.requirements ?? [];
  const allFindings = [...result.findings, ...(result.contract_findings ?? [])].sort((a, b) => a.span[0] - b.span[0]);
  const assumptions = [...result.assumptions, ...(result.contract_assumptions ?? [])];
  return (
    <div className="stack" style={{ gap: 8 }}>
      <div className="row">
        <StatusBadge tone={s.tone}>{s.label}</StatusBadge>
        {onUse && result.proposed_brief ? (
          <Button variant={result.status === "COMPLETE" ? "primary" : "secondary"} disabled={busy} onClick={onUse}>
            {result.status === "COMPLETE"
              ? contract.length > 0
                ? "Use this brief and requirements"
                : "Use this brief"
              : "Use it, assumptions checked"}
          </Button>
        ) : null}
      </div>
      <Highlighted text={text} findings={allFindings} />
      <table className="table" aria-label="What was read">
        <thead>
          <tr>
            <th>What</th>
            <th>Value</th>
            <th>From the words</th>
          </tr>
        </thead>
        <tbody>
          {allFindings.map((f, i) => (
            <tr key={i}>
              <td>{fieldLabel(f.field)}</td>
              <td className="mono">{describeValue(f)}</td>
              <td>
                “{f.text}”{f.how === "assumed" ? <span className="muted"> (assumed)</span> : null}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {contract.length > 0 ? (
        <p className="muted" style={{ margin: 0 }}>
          Requirements for the contract:{" "}
          {contract
            .map((r) => `${QOI_LABEL[String(r.qoi)]?.[0] ?? String(r.qoi)} ${windowText(r.min, r.max, QOI_LABEL[String(r.qoi)]?.[1] ?? "")}`)
            .join("; ")}
          . The task closes only when a check proves each one.
        </p>
      ) : null}
      {assumptions.length > 0 ? (
        <div className="banner" role="note">
          <span className="eyebrow">Assumed</span>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {assumptions.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {result.questions.length > 0 ? (
        <div className="banner" role="alert" style={{ borderLeftColor: "var(--danger)" }}>
          <span className="eyebrow">Questions</span>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {result.questions.map((q) => (
              <li key={q}>{q}</li>
            ))}
          </ul>
        </div>
      ) : null}
      <p className="muted" style={{ margin: 0 }}>
        Directions: {result.conventions}.
      </p>
    </div>
  );
}

/**
 * "Describe the load case": the person writes the problem in their own words, sees which words became which
 * value, and saves it as the design brief only when it reads right. Nothing is applied by reading.
 */
export function StatementProposal({ workspace, onApplied }: { workspace: string; onApplied?: () => void }) {
  const qc = useQueryClient();
  const [text, setText] = useState("");
  const [read, setRead] = useState<{ text: string; result: StatementResult } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);

  const propose = async () => {
    setBusy(true);
    setError(null);
    setDone(null);
    try {
      const env = await api.invoke("cad.propose_brief_from_text", { workspace_dir: workspace, text }, false);
      if (!env.ok || !env.result) {
        setError([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
        return;
      }
      setRead({ text, result: env.result as unknown as StatementResult });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  const use = async () => {
    if (!read?.result.proposed_brief) return;
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke("cad.set_design_brief_3d", read.result.proposed_brief, false);
      if (!env.ok) {
        setError([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
        return;
      }
      let note = "Saved as the design brief. The faces below now show it.";
      const contract = read.result.proposed_contract;
      if (contract && contract.requirements.length > 0) {
        const c = await api.invoke("cad.set_requirement_contract_3d", contract, false);
        note = c.ok
          ? `${note} The ${contract.requirements.length} requirements are the contract now.`
          : `${note} The requirements were not saved: ${[c.error_message, c.recovery_hint].filter(Boolean).join(" ")}`;
        void qc.invalidateQueries({ queryKey: ["requirement-contract"] });
      }
      setDone(note);
      refreshProjectViews(qc);
      void qc.invalidateQueries({ queryKey: ["design-brief"] });
      onApplied?.();
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <details className="card" style={{ padding: 12 }}>
      <summary style={{ cursor: "pointer" }}>
        <strong>Describe the load case in words</strong>{" "}
        <span className="muted">for example “S355, bolted at the left end, 2 kN down at the free end, safety factor 2, 1 million load cycles”</span>
      </summary>
      <div className="stack" style={{ gap: 8, marginTop: 8 }}>
        <textarea
          aria-label="Load case in words"
          rows={3}
          value={text}
          maxLength={20000}
          onChange={(e) => setText(e.target.value)}
          placeholder="Which faces are held, which carry a load (size, direction), the material, the safety factor and how many load cycles it has to take."
        />
        <div className="row">
          <Button variant="secondary" disabled={busy || text.trim() === ""} onClick={() => void propose()}>
            Read it
          </Button>
          {busy ? <Spinner label="Reading" /> : null}
          <span className="muted">Nothing changes until you choose to use the result.</span>
        </div>
        {error ? (
          <div className="banner" role="alert" style={{ borderLeftColor: "var(--danger)" }}>
            {error}
          </div>
        ) : null}
        {done ? (
          <div className="banner" role="status">
            {done}
          </div>
        ) : null}
        {read ? <StatementResultView text={read.text} result={read.result} onUse={() => void use()} busy={busy} /> : null}
      </div>
    </details>
  );
}
