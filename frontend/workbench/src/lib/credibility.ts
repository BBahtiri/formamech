import type { CredibilityTableDoc, EvidenceStatus, PartCheckDoc } from "../api/types";
import type { Tone } from "../kit";
import { capabilityHref } from "./labels";

export const CREDIBILITY_TABLE = "governance.credibility_table_3d";

/** What the evidence says about one factor, in words and as a badge. */
export const SAYS: Record<EvidenceStatus, { label: string; tone: Tone }> = {
  SHOWN: { label: "answered", tone: "ok" },
  PARTLY: { label: "in part", tone: "fallback" },
  AGAINST: { label: "speaks against it", tone: "refused" },
  NONE: { label: "no evidence yet", tone: "neutral" },
};

/** The table of a check, from its own passport. */
export const tableIn = (passport: Record<string, unknown> | undefined): CredibilityTableDoc | null =>
  (passport?.credibility_table as CredibilityTableDoc | undefined) ?? null;

/** A passport file belongs to the last check of its folder, which need not be the one on the screen. */
export const isAbout = (table: CredibilityTableDoc | null, check: PartCheckDoc): boolean =>
  table?.files.some((f) => f.sha256 === check.receipt_sha256) ?? false;

/** Where the next step of a factor is done. A sign-off opens with the report filled in. */
export function stepHref(capability: string, reportPath: string | undefined): string {
  if (capability === "governance.record_hitl_signoff" && reportPath) {
    return `/p/certify?sign=${encodeURIComponent(reportPath)}#signoff`;
  }
  return capabilityHref(capability);
}
