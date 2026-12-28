import type { BandCheckSummary } from "../api/types";
import type { Tone } from "../kit";

export const RECHECK_BANDS = "surrogate.recheck_bands_3d";

export type BandsOf = "other_loads" | "self_heating";

export interface BandRecheckDoc {
  bands_of: BandsOf;
  meaning: string;
  warnings: string[];
  limits: string[];
  checks: BandCheckSummary;
  bands: {
    band: string;
    half_width: number;
    largest_gap: number | null;
    outside: { range: number; asked: number };
    broken: boolean;
  }[];
}

/** What the later checks say about a set of bands. */
export const HOLDS: Record<BandCheckSummary["status"], { label: string; tone: Tone }> = {
  NOT_CHECKED: { label: "not checked since", tone: "neutral" },
  NOTHING_AGAINST: { label: "bands hold so far", tone: "ok" },
  CONFIRMED: { label: "bands confirmed", tone: "certified" },
  BROKEN: { label: "bands no longer hold", tone: "refused" },
};

export const BAND_NAMES: Record<string, string> = {
  max_displacement_mm: "Largest displacement",
  peak_von_mises_mpa: "Peak stress, nodes",
  quadrature_peak_von_mises_mpa: "Peak stress, Gauss points",
  von_mises_mpa: "Stress over the part",
  displacement_mm: "Displacement over the part",
  peak_temperature_rise_k: "Peak temperature rise",
  total_dissipation_mj: "Dissipated energy",
  adiabatic_rise_per_cycle_k_max: "Rise per cycle without heat loss",
  nodal_rise_k: "Temperature over the part",
};

const total = (n: { range: number; asked: number }) => n.range + n.asked;

/** `10 loads solved since, none of the answers outside.` and what would settle it. */
export function checksText(c: BandCheckSummary): string {
  const [solved, out] = [total(c.checked), total(c.outside)];
  const counts = `${solved} ${solved === 1 ? "load" : "loads"} solved since they were measured, ${out || "none"} of the answers outside of a band.`;
  if (c.status === "BROKEN") return `${counts} That is more than the bands allow, so every load is solved until they are measured again.`;
  if (c.status === "NOTHING_AGAINST") return `${counts} ${c.more_to_confirm} more, all within, would confirm them anew.`;
  return counts;
}
