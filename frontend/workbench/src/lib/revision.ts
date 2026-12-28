import type { Tone } from "../kit";
import { designLinks, type DesignLink } from "./designLinks";
import { capabilityHref, capabilityLabel } from "./labels";

export const CHECK_REVISION = "certify.check_revision_3d";

/** The file a revision check is saved as, in the folder of the new version. */
export const REVISION_FILE = "certification_3d/revision_check.json";

export type Decision = "PASS" | "REVIEW" | "FAIL" | "SOLVE_AGAIN" | "TEST_NEEDED" | "NO_LIMIT" | "BLOCKED";

export const DECISION_WORDS: Record<Decision, string> = {
  PASS: "pass",
  REVIEW: "review",
  FAIL: "fail",
  SOLVE_AGAIN: "solve again",
  TEST_NEEDED: "test needed",
  NO_LIMIT: "no limit",
  BLOCKED: "blocked",
};

export const DECISION_TONE: Record<Decision, Tone> = {
  PASS: "ok",
  REVIEW: "fallback",
  FAIL: "refused",
  SOLVE_AGAIN: "unverified",
  TEST_NEEDED: "unverified",
  NO_LIMIT: "neutral",
  BLOCKED: "refused",
};

export interface RevisionRow {
  id: string;
  label: string;
  limit: string | null;
  before: string;
  after: string;
  change_percent: number | null;
  decision: Decision;
  why: string;
  next_capabilities: string[];
}

export interface RevisionDoc {
  decision: Decision;
  workspace_dir: string;
  revision_dir: string;
  before: { step_file: string };
  after: { step_file: string };
  shape: { identical: boolean; summary: string; faces: { changed: string[]; new: string[] } };
  blocked_reason: string | null;
  notes: string[];
  rows: RevisionRow[];
  earlier_results: { name: string; holds: boolean; why: string }[];
  solves: number;
  scope: string;
  receipt_sha256: string;
  /** Only on the result of a run, not in the saved file. */
  report_path?: string;
  markdown_path?: string;
}

/** Whether a row asks for something of a person. */
export const needsALook = (row: RevisionRow): boolean => row.decision !== "PASS" && row.decision !== "NO_LIMIT";

/** Where to take the next step of a row, for the part folder of the new version. */
export function nextLinks(row: RevisionRow, workspace: string): DesignLink[] {
  const elsewhere = row.next_capabilities
    .filter((c) => c !== "certify.check_part_3d" && !c.startsWith("design."))
    .map((c) => ({
      to: c === "cad.set_design_brief_3d" ? "/p/geometry" : capabilityHref(c),
      label: capabilityLabel(c),
    }));
  return [...designLinks(row.next_capabilities, workspace), ...elsewhere];
}
