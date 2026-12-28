import type { Tone } from "../kit";
import { cyclesText } from "./loadCycles";

/** One quantity a requirement contract can hold, as `cad.set_requirement_contract_3d` describes it. */
export interface QoiSpec {
  key: string;
  label: string;
  unit: string;
  evidence: Evidence[];
  definition: string;
}

export type Evidence = "FEM" | "FEM_HELD_OUT" | "CERTIFIED_BOUND";
export type RequirementStatus = "MET" | "VIOLATED" | "UNPROVEN" | "MISSING";
export type ContractStatus = "SATISFIED" | "OPEN" | "VIOLATED";

export interface RequirementDoc {
  id: string;
  qoi: string;
  min: number | null;
  max: number | null;
  evidence: Evidence;
  note: string;
}

export interface ContractDoc {
  schema: string;
  title: string;
  statement: string;
  load_case_sha256: string;
  revision: number;
  supersedes: string | null;
  change_reason: string;
  requirements: RequirementDoc[];
  contract_sha256: string;
}

export interface ContractRequirementResult {
  id: string;
  qoi: string;
  label: string;
  unit: string;
  min: number | null;
  max: number | null;
  window: string;
  evidence: Evidence;
  evidence_label: string;
  note: string;
  /** Null in a load cycle window that was judged: no limit was found. */
  value: number | null;
  interval: [number, number] | null;
  scenarios: { name: string; value: number | null; inside: boolean }[];
  status: RequirementStatus;
  reason: string;
  next_step: string;
  next_capabilities: string[];
}

export interface ContractEvaluation {
  status: ContractStatus;
  contract_sha256: string;
  contract_revision: number;
  title: string;
  blocking_reason: string | null;
  counts: Record<RequirementStatus, number>;
  requirements: ContractRequirementResult[];
  evidence: {
    part_check_receipt_sha256: string | null;
    part_check_path: string | null;
    verdict: string | null;
    verification_tier: string | null;
    brief_sha256: string | null;
    geometry_id: string | null;
    /** Solved life and breaking load, only when a window asks for them. */
    result_receipts?: Record<string, string>;
  };
  claim: { numerical_only: boolean; experimental_validation_tier: string; scope: string };
  evaluation_sha256: string;
}

export interface ContractEvaluateResult {
  workspace_dir: string;
  contract: ContractDoc;
  evaluation: ContractEvaluation;
  closure: { closure_path: string; closure_sha256: string; current: boolean } | null;
}

export interface ContractCloseResult {
  workspace_dir: string;
  closure: { closure_sha256: string; part_check_receipt_sha256: string | null };
  closure_path: string;
}

/** A requirement row being edited. Numbers stay text until saved, so a half-typed value is not lost. */
export interface RequirementDraft {
  key: string;
  qoi: string;
  min: string;
  max: string;
  evidence: Evidence;
  note: string;
}

export const EVIDENCE_LABEL: Record<Evidence, string> = {
  FEM: "FEM, your load",
  FEM_HELD_OUT: "FEM, held-out loads too",
  CERTIFIED_BOUND: "Certified interval",
};

export const STATUS_LABEL: Record<RequirementStatus, string> = {
  MET: "proven",
  VIOLATED: "not met",
  UNPROVEN: "unproven",
  MISSING: "no evidence yet",
};

export const CONTRACT_LABEL: Record<ContractStatus, string> = {
  SATISFIED: "every window proven",
  OPEN: "open",
  VIOLATED: "a window is not met",
};

/** The trust tone of one requirement: certified only when a certified interval proved it. */
export function requirementTone(r: Pick<ContractRequirementResult, "status" | "evidence">): Tone {
  if (r.status === "MET") return r.evidence === "CERTIFIED_BOUND" ? "certified" : r.evidence === "FEM_HELD_OUT" ? "heldout" : "ok";
  if (r.status === "VIOLATED") return "refused";
  if (r.status === "UNPROVEN") return "fallback";
  return "unverified";
}

export function contractTone(s: ContractStatus): Tone {
  return s === "SATISFIED" ? "ok" : s === "VIOLATED" ? "refused" : "unverified";
}

/** Quantities the capability offers, read from its input schema so labels, units and evidence have one source. */
export function qoisFromSchema(schema: Record<string, unknown> | undefined): QoiSpec[] {
  const props = (schema?.properties ?? {}) as Record<string, { items?: { properties?: Record<string, { "x-qois"?: unknown }> } }>;
  const raw = props.requirements?.items?.properties?.qoi?.["x-qois"];
  if (!raw || typeof raw !== "object") return [];
  return Object.values(raw as Record<string, QoiSpec>).filter(
    (q) => typeof q?.key === "string" && typeof q.label === "string" && Array.isArray(q.evidence),
  );
}

let draftCounter = 0;
export const newDraftKey = (): string => `r${++draftCounter}`;

export function draftsFromContract(doc: ContractDoc | null | undefined): RequirementDraft[] {
  if (!doc) return [];
  return doc.requirements.map((r) => ({
    key: newDraftKey(),
    qoi: r.qoi,
    min: r.min === null ? "" : String(r.min),
    max: r.max === null ? "" : String(r.max),
    evidence: r.evidence,
    note: r.note ?? "",
  }));
}

/** The strongest evidence a quantity allows, used as the default for a new row. */
export function defaultEvidence(q: QoiSpec | undefined): Evidence {
  if (!q) return "FEM_HELD_OUT";
  return q.evidence.includes("FEM_HELD_OUT") ? "FEM_HELD_OUT" : (q.evidence[0] ?? "FEM");
}

const parseNumber = (s: string): number | null | "bad" => {
  const t = s.trim().replace(",", ".");
  if (t === "") return null;
  const v = Number(t);
  return Number.isFinite(v) ? v : "bad";
};

/** The arguments of `cad.set_requirement_contract_3d`, or the first problem a person must fix. */
export function contractArguments(
  drafts: RequirementDraft[],
  qois: QoiSpec[],
): { ok: true; requirements: Record<string, unknown>[] } | { ok: false; error: string } {
  if (drafts.length === 0) return { ok: false, error: "Add at least one requirement." };
  const byKey = new Map(qois.map((q) => [q.key, q]));
  const out: Record<string, unknown>[] = [];
  for (const d of drafts) {
    const q = byKey.get(d.qoi);
    if (!q) return { ok: false, error: `Unknown quantity ${d.qoi}.` };
    const min = parseNumber(d.min);
    const max = parseNumber(d.max);
    if (min === "bad" || max === "bad") return { ok: false, error: `${q.label}: the limits must be numbers.` };
    if (min === null && max === null) return { ok: false, error: `${q.label}: give a minimum, a maximum or both.` };
    if (min !== null && max !== null && !(min < max)) return { ok: false, error: `${q.label}: the minimum must be below the maximum.` };
    if (!q.evidence.includes(d.evidence)) return { ok: false, error: `${q.label} cannot be proven by "${EVIDENCE_LABEL[d.evidence]}".` };
    // The server names each row after its quantity and numbers repeats.
    const row: Record<string, unknown> = { qoi: d.qoi, evidence: d.evidence };
    if (min !== null) row.min = min;
    if (max !== null) row.max = max;
    if (d.note.trim()) row.note = d.note.trim();
    out.push(row);
  }
  return { ok: true, requirements: out };
}

/** Whether the drafts say something other than the saved contract (so saving would replace it). */
export function changedFrom(drafts: RequirementDraft[], saved: ContractDoc | null | undefined, qois: QoiSpec[]): boolean {
  if (!saved) return drafts.length > 0;
  const built = contractArguments(drafts, qois);
  if (!built.ok) return true;
  const norm = (r: Record<string, unknown>) =>
    JSON.stringify([r.qoi, r.min ?? null, r.max ?? null, r.evidence, (r.note as string | undefined) ?? ""]);
  const a = built.requirements.map(norm);
  const b = saved.requirements.map((r) => norm({ ...r, note: r.note || undefined }));
  return a.length !== b.length || a.some((x, i) => x !== b[i]);
}

/**
 * The axis of a window bar: the window, the value or interval and some room either side, so a value just outside a
 * limit is visibly outside. A one-sided window gets room on its open side from the value.
 */
export function windowDomain(r: Pick<ContractRequirementResult, "min" | "max" | "value" | "interval" | "scenarios">): [number, number] {
  const xs: number[] = [];
  if (r.min !== null) xs.push(r.min);
  if (r.max !== null) xs.push(r.max);
  if (r.interval) xs.push(...r.interval);
  for (const s of r.scenarios) if (s.value !== null) xs.push(s.value);
  if (r.value !== null) xs.push(r.value);
  let lo = Math.min(...xs);
  let hi = Math.max(...xs);
  if (r.max !== null && r.min === null) lo = Math.min(lo, 0);
  if (!(hi > lo)) {
    const pad = Math.abs(hi) * 0.5 || 1;
    return [lo - pad, hi + pad];
  }
  const pad = (hi - lo) * 0.15;
  return [r.min === null && r.max !== null && lo === 0 ? 0 : lo - pad, hi + pad];
}

/** The unit in which a contract counts how often the load comes. */
export const LOAD_CYCLES = "load cycles";

/** A value of a window. Without a value there is no limit, which only load cycles have. */
export function valueText(v: number | null, unit: string): string {
  if (unit === LOAD_CYCLES) return v === null ? "No limit found" : `${cyclesText(v, 3)} ${unit}`;
  return v === null ? "no value" : `${formatValue(v)}${unit ? ` ${unit}` : ""}`;
}

export function formatValue(v: number): string {
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(3);
  return String(+v.toPrecision(4));
}
