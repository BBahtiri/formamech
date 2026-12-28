/** Reads the results of the elastomer bushing workflow, defensively. */

export const BUSHING_GEOMETRY_CAPABILITY = "cad.generate_bushing_3d";
export const BUSHING_CALIBRATE_CAPABILITY = "validate.calibrate_bushing_twin";
export const BUSHING_EXPORT_CAPABILITY = "export.bushing_material";

export interface ErrorMetrics {
  n: number;
  stiffnessMax: number;
  stiffnessMean: number;
  lossMax: number;
  lossMean: number;
  shareStiffness: number;
  shareLoss: number;
  meetsStiffness: boolean;
  meetsLoss: boolean;
  /** Runs within the stiffness and the loss factor target; null in results saved without it. */
  withinBoth: number | null;
}

export interface BushingPoint {
  specimen: string;
  set: "calibration" | "held-out";
  amplitudeNominal: number;
  frequencyNominal: number;
  measuredK: number;
  measuredEta: number;
  predictedK: number;
  predictedEta: number;
  physicsK: number;
  physicsEta: number;
  inRange: boolean;
}

export interface XY {
  x: number[];
  y: number[];
}

export interface BushingLoop {
  kind: "dynamic" | "quasi-static";
  amplitudeMm: number;
  frequencyHz: number;
  inRange: boolean;
  measured: XY;
  physics: XY;
  firstHarmonic: XY;
  measuredK: number | null;
  predictedK: number;
  measuredAngle: number | null;
  predictedAngle: number;
}

export interface FemCheckRow {
  card: string;
  frequencyHz: number;
  stiffnessDiff: number;
  lossDiff: number;
}

export interface BushingGeometryBlock {
  impliedG: number;
  plausible: boolean;
  plausibleRange: [number, number];
  note: string;
  loadCase: string;
  card: Record<string, unknown>;
  cardWarning: string | null;
  femRows: FemCheckRow[];
  femMaxStiffness: number;
  femMaxLoss: number;
  heat: { powerW: number; peakK: number; meanK: number; adiabaticKPerS: number | null; what: string };
  fieldsNpz: string | null;
  generatedDefault: boolean;
}

export interface BushingResult {
  claim: { level: string; statement: string; meets: boolean; cannotTest: string[]; scope: string };
  data: {
    source: string;
    bushing: string | null;
    direction: string;
    specimens: string[];
    nRuns: number;
    nCalibration: number;
    nHeldOut: number;
    attribution: string | null;
    doi: string | null;
  };
  split: {
    name: string;
    heldOutAmplitudes: number[];
    heldOutFrequencies: number[];
    calibrationSpecimen: string | null;
    heldOutSpecimens: string[];
  };
  targets: { stiffness: number; loss: number };
  hybrid: ErrorMetrics;
  physicsOnly: ErrorMetrics;
  nExtrapolated: number;
  /** Plain interpolation of the calibration runs, scored on the same held-out runs. */
  interpolation: ErrorMetrics | null;
  interpolationUnavailable: string | null;
  /** Held-out runs that do not lie between two calibration runs, so interpolation skips them. */
  interpolationUnanswered: number;
  conformal: {
    available: boolean;
    level: number;
    stiffness: number;
    loss: number;
    coverageStiffness: number;
    coverageLoss: number;
    caveat: string;
  } | null;
  /** Why there is no error bound, when the result says so. */
  conformalUnavailable: string | null;
  points: BushingPoint[];
  loops: BushingLoop[];
  operating: {
    amplitudeMm: number;
    frequencyHz: number;
    inRange: boolean;
    stiffness: number;
    lossFactor: number;
    heatW: number;
  } | null;
  geometry: BushingGeometryBlock | null;
  twinPath: string | null;
}

type Obj = Record<string, unknown>;
const obj = (v: unknown): Obj | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Obj) : null);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const n0 = (v: unknown): number => num(v) ?? 0;
const str = (v: unknown, d = ""): string => (typeof v === "string" ? v : d);
const nums = (v: unknown): number[] => (Array.isArray(v) ? v.filter((x): x is number => typeof x === "number") : []);
const strs = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);

function metrics(v: unknown): ErrorMetrics | null {
  const m = obj(v);
  if (!m) return null;
  const k = num(m.stiffness_error_max_rel);
  const l = num(m.loss_factor_error_max_rel);
  if (k === null || l === null) return null;
  return {
    n: n0(m.n),
    stiffnessMax: k,
    stiffnessMean: n0(m.stiffness_error_mean_rel),
    lossMax: l,
    lossMean: n0(m.loss_factor_error_mean_rel),
    shareStiffness: n0(m.share_within_stiffness_target),
    shareLoss: n0(m.share_within_loss_factor_target),
    meetsStiffness: m.meets_stiffness_target_everywhere === true,
    meetsLoss: m.meets_loss_factor_target_everywhere === true,
    withinBoth: num(m.n_within_both_targets),
  };
}

function xy(v: unknown): XY {
  const o = obj(v);
  const x = nums(o?.displacement_mm);
  const y = nums(o?.force_n);
  return x.length === y.length ? { x, y } : { x: [], y: [] };
}

function geometryBlock(v: unknown): BushingGeometryBlock | null {
  const g = obj(v);
  if (!g) return null;
  const card = obj(g.material_card);
  const fem = obj(g.fem_check);
  const heat = obj(g.self_heating);
  const range = nums(g.plausible_range_mpa);
  if (!card || !fem || !heat) return null;
  return {
    impliedG: n0(g.implied_shear_modulus_mpa),
    plausible: g.implied_shear_modulus_plausible === true,
    plausibleRange: [range[0] ?? 0, range[1] ?? 0],
    note: str(g.note),
    loadCase: str(g.load_case),
    card,
    cardWarning: typeof g.card_warning === "string" ? g.card_warning : null,
    femRows: (Array.isArray(fem.rows) ? fem.rows : []).flatMap((r) => {
      const o = obj(r);
      return o
        ? [
            {
              card: str(o.card),
              frequencyHz: n0(o.frequency_hz),
              stiffnessDiff: n0(o.stiffness_difference_rel),
              lossDiff: n0(o.loss_factor_difference_rel),
            },
          ]
        : [];
    }),
    femMaxStiffness: n0(fem.max_stiffness_difference_rel),
    femMaxLoss: n0(fem.max_loss_factor_difference_rel),
    heat: {
      powerW: n0(heat.heat_power_w),
      peakK: n0(heat.peak_temperature_rise_k),
      meanK: n0(heat.mean_temperature_rise_k),
      adiabaticKPerS: num(heat.adiabatic_rise_rate_k_per_s),
      what: str(heat.what),
    },
    fieldsNpz: typeof g.fields_npz === "string" ? g.fields_npz : null,
    generatedDefault: g.generated_default_geometry === true,
  };
}

/** Parses a validate.calibrate_bushing_twin result; null if it is not one. */
export function parseBushing(result: unknown): BushingResult | null {
  const r = obj(result);
  if (!r || r.schema !== "formamech.bushing-flagship-v1") return null;
  const claim = obj(r.claim);
  const data = obj(r.data);
  const split = obj(r.split);
  const targets = obj(r.targets);
  const held = obj(r.held_out);
  const hybrid = metrics(held?.hybrid);
  const physicsOnly = metrics(held?.physics_only);
  if (!claim || !data || !split || !targets || !held || !hybrid || !physicsOnly) return null;
  const conf = obj(r.conformal);
  const base = obj(held.interpolation);
  const op = obj(r.operating_point);
  const points: BushingPoint[] = (Array.isArray(r.points) ? r.points : []).flatMap((p) => {
    const o = obj(p);
    if (!o) return [];
    return [
      {
        specimen: str(o.specimen),
        set: o.set === "held-out" ? "held-out" : "calibration",
        amplitudeNominal: n0(o.amplitude_nominal_mm),
        frequencyNominal: n0(o.frequency_nominal_hz),
        measuredK: n0(o.measured_dynamic_stiffness_n_per_mm),
        measuredEta: n0(o.measured_loss_factor),
        predictedK: n0(o.predicted_dynamic_stiffness_n_per_mm),
        predictedEta: n0(o.predicted_loss_factor),
        physicsK: n0(o.physics_dynamic_stiffness_n_per_mm),
        physicsEta: n0(o.physics_loss_factor),
        inRange: o.in_calibrated_range !== false,
      },
    ];
  });
  const loops: BushingLoop[] = (Array.isArray(r.loops) ? r.loops : []).flatMap((l) => {
    const o = obj(l);
    if (!o) return [];
    return [
      {
        kind: o.kind === "quasi-static" ? "quasi-static" : "dynamic",
        amplitudeMm: n0(o.amplitude_mm),
        frequencyHz: n0(o.frequency_hz),
        inRange: o.in_calibrated_range === true,
        measured: xy(o.measured),
        physics: xy(o.physics_loop),
        firstHarmonic: xy(o.first_harmonic_loop),
        measuredK: num(o.measured_dynamic_stiffness_n_per_mm),
        predictedK: n0(o.predicted_dynamic_stiffness_n_per_mm),
        measuredAngle: num(o.measured_loss_angle_deg),
        predictedAngle: n0(o.predicted_loss_angle_deg),
      },
    ];
  });
  return {
    claim: {
      level: str(claim.level),
      statement: str(claim.statement),
      meets: claim.meets_targets_everywhere === true,
      cannotTest: strs(claim.cannot_test),
      scope: str(claim.scope),
    },
    data: {
      source: str(data.source, "test data"),
      bushing: typeof data.bushing === "string" ? data.bushing : null,
      direction: str(data.direction),
      specimens: strs(data.specimens),
      nRuns: n0(data.n_runs),
      nCalibration: n0(data.n_calibration),
      nHeldOut: n0(data.n_held_out),
      attribution: typeof data.attribution === "string" ? data.attribution : null,
      doi: typeof data.doi === "string" ? data.doi : null,
    },
    split: {
      name: str(split.name),
      heldOutAmplitudes: nums(split.held_out_amplitudes_mm),
      heldOutFrequencies: nums(split.held_out_frequencies_hz),
      calibrationSpecimen: typeof split.calibration_specimen === "string" ? split.calibration_specimen : null,
      heldOutSpecimens: strs(split.held_out_specimens),
    },
    targets: { stiffness: n0(targets.stiffness_rel), loss: n0(targets.loss_factor_rel) },
    hybrid,
    physicsOnly,
    nExtrapolated: n0(held.n_extrapolated),
    interpolation: base?.available === true ? metrics(base) : null,
    interpolationUnavailable: base?.available === false && typeof base.reason === "string" ? base.reason : null,
    interpolationUnanswered: n0(base?.n_unanswered),
    conformal:
      conf && conf.available === true
        ? {
            available: true,
            level: n0(conf.level),
            stiffness: n0(conf.stiffness_bound_rel),
            loss: n0(conf.loss_factor_bound_rel),
            coverageStiffness: n0(conf.held_out_coverage_stiffness),
            coverageLoss: n0(conf.held_out_coverage_loss_factor),
            caveat: str(conf.caveat),
          }
        : null,
    conformalUnavailable: conf && conf.available === false && typeof conf.reason === "string" ? conf.reason : null,
    points,
    loops,
    operating: op
      ? {
          amplitudeMm: n0(op.amplitude_mm),
          frequencyHz: n0(op.frequency_hz),
          inRange: op.in_calibrated_range === true,
          stiffness: n0(op.dynamic_stiffness_n_per_mm),
          lossFactor: n0(op.loss_factor),
          heatW: n0(op.heat_power_w),
        }
      : null,
    geometry: geometryBlock(r.geometry),
    twinPath: typeof r.twin_path === "string" ? r.twin_path : null,
  };
}

/** Amplitudes worth plotting: every held-out one, plus the smallest and largest calibration ones. */
export function plottedAmplitudes(points: BushingPoint[]): { amplitude: number; set: BushingPoint["set"] }[] {
  const byAmp = new Map<number, BushingPoint["set"]>();
  for (const p of points) {
    if (!byAmp.has(p.amplitudeNominal) || p.set === "held-out") byAmp.set(p.amplitudeNominal, p.set);
  }
  const amps = [...byAmp.keys()].sort((a, b) => a - b);
  const held = amps.filter((a) => byAmp.get(a) === "held-out");
  const cal = amps.filter((a) => byAmp.get(a) === "calibration");
  const picked = new Set<number>(held.length > 0 ? held : amps.slice(0, 3));
  if (cal.length > 0) {
    picked.add(cal[0] as number);
    picked.add(cal[cal.length - 1] as number);
  }
  return [...picked].sort((a, b) => a - b).map((a) => ({ amplitude: a, set: byAmp.get(a) ?? "calibration" }));
}

/**
 * Measured and predicted values along frequency for one amplitude (and one specimen, when given), sorted by
 * frequency. Runs of different specimens at the same amplitude are separate curves, never one line.
 */
export function seriesAt(points: BushingPoint[], amplitude: number, specimen?: string) {
  const pts = points
    .filter((p) => Math.abs(p.amplitudeNominal - amplitude) < 1e-9 && (specimen === undefined || p.specimen === specimen))
    .sort((a, b) => a.frequencyNominal - b.frequencyNominal);
  return {
    frequency: pts.map((p) => p.frequencyNominal),
    measuredK: pts.map((p) => p.measuredK),
    predictedK: pts.map((p) => p.predictedK),
    measuredEta: pts.map((p) => p.measuredEta),
    predictedEta: pts.map((p) => p.predictedEta),
    set: pts.some((p) => p.set === "held-out") ? ("held-out" as const) : ("calibration" as const),
  };
}

/** The amplitude closest to ``target`` that every specimen was run at, for the specimen-split chart. */
export function sharedAmplitude(points: BushingPoint[], target = 0.1): number | null {
  const specimens = [...new Set(points.map((p) => p.specimen))];
  const amps = [...new Set(points.map((p) => p.amplitudeNominal))].filter((a) =>
    specimens.every((s) => points.some((p) => p.specimen === s && p.amplitudeNominal === a)),
  );
  if (amps.length === 0) return null;
  return amps.reduce((best, a) => (Math.abs(a - target) < Math.abs(best - target) ? a : best));
}

export const pct = (v: number, digits = 1): string => `${(100 * v).toFixed(digits)} %`;
