import type { RobotStatus } from "../api/types";
import type { Tone } from "../kit";
import { hasSchema } from "./robotics";
import type { FormPatch } from "./robotSelection";

export const EVIDENCE = "export.robot_evidence_package";

/** How a check, or a requirement with its checks, stands. */
export type EvidenceState = "HOLDS" | "AGAINST" | "ANSWERED" | "UNPROVEN" | "OUT_OF_DATE" | "NOT_MADE";

export interface EvidenceCheck {
  /** C1, C2 … as on the page. */
  id: string;
  capability: string;
  label: string;
  asks: string;
  state: EvidenceState;
  answer: string | null;
  /** What it was computed from, in words. */
  basis: string | null;
  log_of: "real robot" | "simulated" | "not known" | null;
  run: { entry_sha256: string; timestamp_utc: string } | null;
  earlier_runs: { state: EvidenceState; answer: string; times: number }[];
}

export interface EvidenceRequirement {
  id: string;
  text: string;
  /** Ids of the checks that answer it. */
  shown_by: string[];
  capabilities: string[];
  state: EvidenceState;
}

/** export.robot_evidence_package: what a project shows about a robot, and what is open. */
export interface RobotEvidence {
  schema: "formamech.robot-evidence-v1";
  robot: { file: string; name: string; model_sha256: string };
  intended_use: string;
  as_of_utc: string | null;
  reading: string;
  open_points: { about: string; text: string; capability: string | null }[];
  requirements: EvidenceRequirement[];
  checks: EvidenceCheck[];
  handed_on: EvidenceCheck[];
  files: { path: string }[];
  left_out: { path: string; why: string }[];
  scope: string;
  claim_level: string;
  receipt_sha256: string;
  evidence_file: string;
  page_file: string;
  package_file: string;
}

export const isRobotEvidence = (r: unknown): r is RobotEvidence => hasSchema(r, "formamech.robot-evidence-v1");

export const OF_CHECK: Record<EvidenceState, { label: string; tone: Tone }> = {
  HOLDS: { label: "holds", tone: "ok" },
  AGAINST: { label: "does not hold", tone: "refused" },
  ANSWERED: { label: "for you to judge", tone: "unverified" },
  UNPROVEN: { label: "not shown", tone: "fallback" },
  OUT_OF_DATE: { label: "out of date", tone: "fallback" },
  NOT_MADE: { label: "not made", tone: "neutral" },
};

/** A requirement is only as good as the checks it names; whether they are enough is for a person to say. */
export const OF_REQUIREMENT: Record<EvidenceState, { label: string; tone: Tone }> = {
  ...OF_CHECK,
  HOLDS: { label: "its checks hold", tone: "ok" },
  AGAINST: { label: "a check says no", tone: "refused" },
};

/**
 * Puts the robot's own requirements into the form: those of its last package, or none. Sent as they stand, so what
 * the form shows is what the next package says. Applied once for each robot, not over what somebody is typing.
 */
export function requirementsOf(status: RobotStatus | undefined, last: RobotEvidence | null): FormPatch | undefined {
  const file = status?.robot?.file;
  if (!status || !file) return undefined;
  const mine = last?.robot.file === file ? last : null;
  return {
    version: 2 * (status.robots.indexOf(file) + 1) + (mine ? 1 : 0),
    apply: (form) => ({
      ...form,
      intended_use: mine?.intended_use || undefined,
      requirements: (mine?.requirements ?? []).map((r) => ({ text: r.text, shown_by: r.capabilities })),
    }),
  };
}
