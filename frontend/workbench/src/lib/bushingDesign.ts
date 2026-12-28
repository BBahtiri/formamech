/** Reads the results of the hysteresis-to-part search and of taking a design over, defensively. */

export const BUSHING_DESIGN_CAPABILITY = "design.bushing_for_hysteresis";
export const BUSHING_ADOPT_CAPABILITY = "design.adopt_bushing_design";

type Obj = Record<string, unknown>;

const obj = (v: unknown): Obj | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Obj) : null);
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown, fallback = ""): string => (typeof v === "string" ? v : fallback);
const nums = (v: unknown): number[] => arr(v).map((x) => (typeof x === "number" ? x : NaN));

export type DesignVerdict = "PASS" | "NEAR_MISS" | "FAIL";

export interface Achieved {
  case: string;
  frequencyHz: number;
  targetK: number;
  targetEta: number | null;
  achievedK: number;
  achievedEta: number;
  stiffnessError: number;
  lossError: number | null;
}

export interface DesignGeometry {
  innerRadius: number;
  outerRadius: number;
  length: number;
  voidHalfAngle: number;
}

export interface DesignCandidate {
  id: string;
  stage: string;
  verdict: DesignVerdict;
  geometry: DesignGeometry;
  geometryDoc: Obj;
  wall: number;
  volume: number;
  compound: string;
  scale: number;
  scaleNeeded: number;
  storageModulus: number | null;
  nominalStrain: number;
  inRange: boolean;
  stiffnessErrorMax: number;
  lossErrorMax: number | null;
  worst: number;
  reasons: string[];
  achieved: Achieved[];
  strainPeak: number | null;
  strainRms: number | null;
  screeningAgreement: number | null;
}

export interface ShortlistRow {
  compound: string;
  kept: boolean;
  reason: string;
  lossError: number | null;
  lossAtTargets: number[];
}

export interface CompoundSummary {
  name: string;
  bushing: string | null;
  specimen: string | null;
  storageModulus: number | null;
  lossFactor: number | null;
  midBandHz: number | null;
  strainBand: [number, number] | null;
  assumedGeometry: boolean;
}

export interface Loop {
  case: string;
  frequencyHz: number;
  amplitudeMm: number;
  target: { x: number[]; y: number[] };
  design: { x: number[]; y: number[] };
  targetEtaGiven: boolean;
  energyTarget: number | null;
  energyDesign: number | null;
}

export interface OffDesign {
  amplitudeMm: number;
  frequencyHz: number;
  designK: number;
  designEta: number;
  targetK: number | null;
  targetEta: number | null;
  inRange: boolean;
}

export interface DesignResult {
  claim: { level: string; statement: string; found: boolean; cannotTest: string[]; scope: string };
  amplitudeMm: number;
  source: string;
  sourceBushing: string | null;
  tolerances: { stiffness: number; loss: number };
  rankBy: string;
  best: DesignCandidate | null;
  verified: DesignCandidate[];
  candidates: DesignCandidate[];
  shortlist: ShortlistRow[];
  compounds: CompoundSummary[];
  curves: {
    case: string;
    frequency: number[];
    designK: number[];
    designEta: number[];
    targetK: number[] | null;
    targetEta: number[] | null;
    /** Part of the target curve lies outside its twin's calibrated band. */
    targetOutside: boolean;
  } | null;
  loops: Loop[];
  offDesign: OffDesign[];
  solverCheck: number | null;
  search: { evaluated: number; verified: number; skipped: number; wallTime: number | null };
  designPath: string | null;
  receipt: string | null;
}

function parseVerdict(v: unknown): DesignVerdict {
  return v === "PASS" || v === "NEAR_MISS" ? v : "FAIL";
}

export function parseCandidate(v: unknown): DesignCandidate | null {
  const c = obj(v);
  const g = obj(c?.["geometry"]);
  if (!c || !g) return null;
  const modulus = obj(c["shear_modulus_mpa_at_first_target"]);
  return {
    id: str(c["candidate_id"], "?"),
    stage: str(c["stage"]),
    verdict: parseVerdict(c["verdict"]),
    geometry: {
      innerRadius: num(g["inner_radius_mm"]) ?? NaN,
      outerRadius: num(g["outer_radius_mm"]) ?? NaN,
      length: num(g["length_mm"]) ?? NaN,
      voidHalfAngle: num(g["void_half_angle_deg"]) ?? 0,
    },
    geometryDoc: g,
    wall: num(c["wall_mm"]) ?? NaN,
    volume: num(c["rubber_volume_mm3"]) ?? NaN,
    compound: str(c["compound"], "?"),
    scale: num(c["scale"]) ?? NaN,
    scaleNeeded: num(c["scale_needed"]) ?? NaN,
    storageModulus: num(modulus?.["storage"]),
    nominalStrain: num(c["nominal_shear_strain"]) ?? NaN,
    inRange: c["in_calibrated_range"] !== false,
    stiffnessErrorMax: num(c["stiffness_error_max_rel"]) ?? NaN,
    lossErrorMax: num(c["loss_factor_error_max_rel"]),
    worst: num(c["worst_error_over_window"]) ?? NaN,
    reasons: arr(c["reasons"]).map((r) => str(r)),
    achieved: arr(c["achieved"]).flatMap((a) => {
      const o = obj(a);
      if (!o) return [];
      return [
        {
          case: str(o["case"], "radial_x"),
          frequencyHz: num(o["frequency_hz"]) ?? NaN,
          targetK: num(o["dynamic_stiffness_n_per_mm"]) ?? NaN,
          targetEta: num(o["loss_factor"]),
          achievedK: num(o["achieved_dynamic_stiffness_n_per_mm"]) ?? NaN,
          achievedEta: num(o["achieved_loss_factor"]) ?? NaN,
          stiffnessError: num(o["stiffness_error_rel"]) ?? NaN,
          lossError: num(o["loss_factor_error_rel"]),
        },
      ];
    }),
    strainPeak: num(c["fem_shear_strain_peak"]),
    strainRms: num(c["fem_shear_strain_rms"]),
    screeningAgreement: num(c["screening_agreement_rel"]),
  };
}

const xy = (v: unknown): { x: number[]; y: number[] } => {
  const o = obj(v);
  return { x: nums(o?.["displacement_mm"]), y: nums(o?.["force_n"]) };
};

export function parseDesign(result: unknown): DesignResult | null {
  const r = obj(result);
  if (!r || r["schema"] !== "formamech.bushing-hysteresis-design-v1") return null;
  const claim = obj(r["claim"]) ?? {};
  const req = obj(r["requirements"]) ?? {};
  const src = obj(req["source"]) ?? {};
  const opts = obj(r["options"]) ?? {};
  const search = obj(r["search"]) ?? {};
  const curves = obj(r["curves"]);
  const cands = (key: string) => arr(r[key]).flatMap((c) => parseCandidate(c) ?? []);
  return {
    claim: {
      level: str(claim["level"], "numerical-design"),
      statement: str(claim["statement"]),
      found: claim["found_passing_design"] === true,
      cannotTest: arr(claim["cannot_test"]).map((c) => str(c)),
      scope: str(claim["scope"]),
    },
    amplitudeMm: num(req["amplitude_mm"]) ?? NaN,
    source: str(src["source"], "typed in"),
    sourceBushing: typeof src["bushing"] === "string" ? src["bushing"] : null,
    tolerances: { stiffness: num(opts["stiffness_tolerance_rel"]) ?? 0.05, loss: num(opts["loss_factor_tolerance_rel"]) ?? 0.1 },
    rankBy: str(opts["rank_by"], "lowest_strain"),
    best: parseCandidate(r["best"]),
    verified: cands("verified"),
    candidates: cands("candidates"),
    shortlist: arr(r["shortlist"]).flatMap((s) => {
      const o = obj(s);
      if (!o) return [];
      return [
        {
          compound: str(o["compound"], "?"),
          kept: o["kept"] === true,
          reason: str(o["reason"]),
          lossError: num(o["loss_factor_error_max_rel"]),
          lossAtTargets: nums(o["loss_factor_at_targets"]),
        },
      ];
    }),
    compounds: arr(r["compounds"]).flatMap((c) => {
      const o = obj(c);
      if (!o) return [];
      const s = obj(o["source"]) ?? {};
      const band = nums(o["shear_strain_band"]);
      return [
        {
          name: str(o["name"], "?"),
          bushing: typeof s["bushing"] === "string" ? s["bushing"] : null,
          specimen: typeof s["specimen"] === "string" ? s["specimen"] : null,
          storageModulus: num(o["storage_modulus_mpa_at_mid_band"]),
          lossFactor: num(o["loss_factor_at_mid_band"]),
          midBandHz: num(o["mid_band_hz"]),
          strainBand: band.length === 2 ? [band[0] as number, band[1] as number] : null,
          assumedGeometry: o["reference_geometry_assumed"] !== false,
        },
      ];
    }),
    curves: curves
      ? {
          case: str(curves["case"], "radial_x"),
          frequency: nums(curves["frequency_hz"]),
          designK: nums(curves["design_dynamic_stiffness_n_per_mm"]),
          designEta: nums(curves["design_loss_factor"]),
          targetK: Array.isArray(curves["target_dynamic_stiffness_n_per_mm"]) ? nums(curves["target_dynamic_stiffness_n_per_mm"]) : null,
          targetEta: Array.isArray(curves["target_loss_factor"]) ? nums(curves["target_loss_factor"]) : null,
          targetOutside: arr(curves["target_in_range"]).includes(false),
        }
      : null,
    loops: arr(r["loops"]).flatMap((l) => {
      const o = obj(l);
      if (!o) return [];
      return [
        {
          case: str(o["case"], "radial_x"),
          frequencyHz: num(o["frequency_hz"]) ?? NaN,
          amplitudeMm: num(o["amplitude_mm"]) ?? NaN,
          target: xy(o["target"]),
          design: xy(o["design"]),
          targetEtaGiven: o["target_loss_factor_given"] !== false,
          energyTarget: num(o["energy_per_cycle_target_mj"]),
          energyDesign: num(o["energy_per_cycle_design_mj"]),
        },
      ];
    }),
    offDesign: arr(r["off_design_amplitude"]).flatMap((e) => {
      const o = obj(e);
      if (!o) return [];
      return [
        {
          amplitudeMm: num(o["amplitude_mm"]) ?? NaN,
          frequencyHz: num(o["frequency_hz"]) ?? NaN,
          designK: num(o["design_dynamic_stiffness_n_per_mm"]) ?? NaN,
          designEta: num(o["design_loss_factor"]) ?? NaN,
          targetK: num(o["target_dynamic_stiffness_n_per_mm"]),
          targetEta: num(o["target_loss_factor"]),
          inRange: o["compound_in_range"] !== false && o["target_in_range"] !== false,
        },
      ];
    }),
    solverCheck: num(obj(r["solver_check"])?.["iterative_vs_direct_rel"]),
    search: {
      evaluated: num(search["n_evaluated"]) ?? 0,
      verified: num(search["n_verified"]) ?? 0,
      skipped: num(search["n_skipped_for_time"]) ?? 0,
      wallTime: num(search["wall_time_s"]),
    },
    designPath: typeof r["design_path"] === "string" ? r["design_path"] : null,
    receipt: typeof r["receipt_sha256"] === "string" ? r["receipt_sha256"] : null,
  };
}

export const VERDICT_LABEL: Record<DesignVerdict, string> = {
  PASS: "meets every target",
  NEAR_MISS: "near miss",
  FAIL: "misses",
};

export const RANK_LABEL: Record<string, string> = {
  lowest_strain: "lowest rubber strain",
  least_rubber: "least rubber",
  closest: "closest to the targets",
};

export const CASE_LABEL: Record<string, string> = {
  radial_x: "radial x",
  radial_y: "radial y",
  axial: "axial",
};

/** "15.0 / 20.9 mm, 51.8 mm long, voids ±30°" */
export function geometryText(g: DesignGeometry): string {
  const voids = g.voidHalfAngle > 0 ? `, voids ±${g.voidHalfAngle.toFixed(0)}°` : "";
  return `${g.innerRadius.toFixed(1)} / ${g.outerRadius.toFixed(1)} mm, ${g.length.toFixed(1)} mm long${voids}`;
}

export interface CardRow {
  case: string;
  frequencyHz: number;
  targetK: number;
  cardK: number;
  stiffnessError: number;
  targetEta: number | null;
  cardEta: number;
  lossError: number | null;
}

export interface AdoptedDesign {
  statement: string;
  meets: boolean;
  candidateId: string;
  /** Receipt of the search the part was taken from, so the same candidate id of another search is not marked. */
  designReceipt: string | null;
  compound: string;
  geometry: DesignGeometry | null;
  cardRows: CardRow[];
  cardOk: boolean;
  cardWarning: string | null;
  step: { written: boolean; path: string | null; reason: string | null; volumeDiff: number | null };
  heat: { powerW: number | null; peakK: number | null };
  workspace: string | null;
  cannotTest: string[];
}

export function parseAdopted(result: unknown): AdoptedDesign | null {
  const r = obj(result);
  if (!r || r["schema"] !== "formamech.bushing-design-adopted-v1") return null;
  const claim = obj(r["claim"]) ?? {};
  const geo = obj(r["geometry"]) ?? {};
  const params = obj(geo["parameters"]);
  const check = obj(geo["card_check"]) ?? {};
  const step = obj(geo["step"]) ?? {};
  const heat = obj(geo["self_heating"]) ?? {};
  const design = obj(r["design"]) ?? {};
  const cand = obj(design["candidate"]) ?? {};
  return {
    statement: str(claim["statement"]),
    meets: claim["meets_targets"] === true,
    candidateId: str(cand["candidate_id"], "?"),
    designReceipt: typeof obj(r["data"])?.["design_receipt_sha256"] === "string" ? str(obj(r["data"])?.["design_receipt_sha256"]) : null,
    compound: str(cand["compound"], "?"),
    geometry: params
      ? {
          innerRadius: num(params["inner_radius_mm"]) ?? NaN,
          outerRadius: num(params["outer_radius_mm"]) ?? NaN,
          length: num(params["length_mm"]) ?? NaN,
          voidHalfAngle: num(params["void_half_angle_deg"]) ?? 0,
        }
      : null,
    cardRows: arr(check["rows"]).flatMap((row) => {
      const o = obj(row);
      if (!o) return [];
      return [
        {
          case: str(o["case"], "radial_x"),
          frequencyHz: num(o["frequency_hz"]) ?? NaN,
          targetK: num(o["target_dynamic_stiffness_n_per_mm"]) ?? NaN,
          cardK: num(o["card_dynamic_stiffness_n_per_mm"]) ?? NaN,
          stiffnessError: num(o["stiffness_error_rel"]) ?? NaN,
          targetEta: num(o["target_loss_factor"]),
          cardEta: num(o["card_loss_factor"]) ?? NaN,
          lossError: num(o["loss_factor_error_rel"]),
        },
      ];
    }),
    cardOk: check["within_targets"] === true,
    cardWarning: typeof check["warning"] === "string" ? check["warning"] : null,
    step: {
      written: step["written"] === true,
      path: typeof step["path"] === "string" ? step["path"] : null,
      reason: typeof step["reason"] === "string" ? step["reason"] : null,
      volumeDiff: num(step["volume_difference_rel"]),
    },
    heat: { powerW: num(heat["heat_power_w"]), peakK: num(heat["peak_temperature_rise_k"]) },
    workspace: typeof r["workspace_dir"] === "string" ? r["workspace_dir"] : null,
    cannotTest: arr(claim["cannot_test"]).map((c) => str(c)),
  };
}
