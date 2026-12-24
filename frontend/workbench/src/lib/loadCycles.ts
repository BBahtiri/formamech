import type { DesignBriefDoc, LoadCyclesDoc } from "../api/types";

/** Where the S-N curve comes from: the brief's material, the tensile strength of a metal, or a datasheet. */
export type CurveSource = "typical" | "tensile" | "datasheet";
export type AlloyFamily = "steel" | "aluminium" | "titanium";

/** How often the load comes, as a person fills it in. */
export interface CyclesDraft {
  planned: number;
  /** Lowest load of a cycle over the highest. */
  ratio: number;
  curve: CurveSource;
  family: AlloyFamily;
  tensile: number;
  coefficient: number;
  exponent: number;
  endurance: number;
}

export const newCycles = (curve: CurveSource): CyclesDraft => ({
  planned: 1e6,
  ratio: 0,
  curve,
  family: "steel",
  tensile: Number.NaN,
  coefficient: Number.NaN,
  exponent: Number.NaN,
  endurance: Number.NaN,
});

/** What a saved brief says, or null when its load comes a few times only. */
export function cyclesFromBrief(brief: DesignBriefDoc | null): CyclesDraft | null {
  const saved = brief?.load_cycles;
  if (!saved) return null;
  const given = saved.given;
  const curve = given.fatigue_strength_coeff_mpa !== undefined ? "datasheet" : given.ultimate_tensile_mpa !== undefined ? "tensile" : "typical";
  return {
    planned: saved.planned_cycles,
    ratio: saved.load_ratio,
    curve,
    family: given.alloy_family ?? "steel",
    tensile: given.ultimate_tensile_mpa ?? Number.NaN,
    coefficient: given.fatigue_strength_coeff_mpa ?? Number.NaN,
    exponent: given.fatigue_strength_exp ?? Number.NaN,
    endurance: given.endurance_limit_mpa ?? Number.NaN,
  };
}

/** The `load_cycles` of `cad.set_design_brief_3d`, or the first thing that still has to be filled in. */
export function cyclesArguments(d: CyclesDraft): { ok: true; args: Record<string, unknown> } | { ok: false; error: string } {
  const bad = (error: string) => ({ ok: false as const, error });
  if (!(d.planned >= 1)) return bad("Say how many load cycles the part has to take.");
  if (d.planned > 1e12) return bad("Load cycles are counted up to 1,000 billion.");
  if (!(d.ratio >= -1 && d.ratio < 1)) return bad("The lowest load over the highest must be from -1 to below 1.");
  const args: Record<string, unknown> = { planned_cycles: d.planned, load_ratio: d.ratio };
  if (d.curve !== "typical") {
    if (!(d.tensile > 0)) return bad("The S-N curve needs the tensile strength of the material.");
    args.ultimate_tensile_mpa = d.tensile;
  }
  if (d.curve === "tensile") args.alloy_family = d.family;
  if (d.curve === "datasheet") {
    if (!(d.coefficient > 0)) return bad("The coefficient of the S-N curve must be above zero.");
    if (!(d.exponent > -1 && d.exponent < 0)) return bad("The exponent of the S-N curve must be between -1 and 0, such as -0.09.");
    args.fatigue_strength_coeff_mpa = d.coefficient;
    args.fatigue_strength_exp = d.exponent;
  }
  if (Number.isFinite(d.endurance)) {
    if (d.endurance < 0) return bad("The endurance limit cannot be below zero.");
    args.endurance_limit_mpa = d.endurance;
  }
  return { ok: true, args };
}

/** Preset materials that bring an S-N curve, from the input schema of `cad.set_design_brief_3d`. */
export function presetsWithCurve(schema: Record<string, unknown> | undefined): string[] {
  const props = (schema?.properties ?? {}) as Record<string, { "x-presets-with-curve"?: unknown }>;
  const known = props.load_cycles?.["x-presets-with-curve"];
  return Array.isArray(known) ? known.map(String) : [];
}

/** Load cycles as people read them: 4.1 million, 18,600, less than 1. */
export function cyclesText(count: number, digits = 2): string {
  if (count < 1) return "Less than 1";
  if (count >= 1e12) return "More than 1,000 billion";
  const short = (n: number) => Number(n.toPrecision(digits)).toLocaleString("en-US");
  if (count >= 1e9) return `${short(count / 1e9)} billion`;
  if (count >= 1e6) return `${short(count / 1e6)} million`;
  return short(count);
}

/** Load cycles until a crack starts, in a result that counted them. */
export const untilCrackText = (r: { cycles_until_crack?: number | null; never_cracks?: boolean }): string | null =>
  r.never_cracks ? "No limit found" : typeof r.cycles_until_crack === "number" ? cyclesText(r.cycles_until_crack) : null;

/** The peak stress a part of this material may have once, and for all its load cycles. */
export const limitOf = (brief: DesignBriefDoc): number =>
  Math.min(brief.material.allowable_von_mises_mpa, brief.load_cycles?.bearable_mpa ?? Number.POSITIVE_INFINITY);

/** "for 2 million load cycles", after a stress that holds for that many. */
export const forCycles = (c: Pick<LoadCyclesDoc, "planned_cycles"> | undefined): string =>
  c ? ` for ${cyclesText(c.planned_cycles, 4)} load cycles` : "";
