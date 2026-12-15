/** Reads the result of multiphysics.solve_cyclic_self_heating_3d, defensively. */

export const SELF_HEATING_CAPABILITY = "multiphysics.solve_cyclic_self_heating_3d";

export interface CycleRow {
  cycle: number;
  externalWork: number;
  dissipation: number;
  storedChange: number;
  levels: number[] | null;
  meanTemperatureK: number | null;
}

export interface SelfHeating {
  steps: { time: number[]; displacement: number[]; force: number[]; meanT: number[]; maxT: number[] };
  cycles: CycleRow[];
  peakRiseK: number;
  adiabaticRiseK: number;
  totalDissipationMj: number;
  /** Mechanical energy audit. */
  audit: {
    passed: boolean;
    closureOk: boolean;
    closureError: number;
    closureTolerance: number;
    secondLawOk: boolean;
    cycleClosed: boolean;
    cycleWorkOk: boolean | null;
    cycleWork: number | null;
    levelTotals: number[] | null;
  };
  heat: { releasedJ: number; storedJ: number; lossJ: number; residualRel: number };
  activationK: number;
  /** Temperature the part started at (K). */
  initialK: number;
  warnings: string[];
  scope: string;
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const nums = (v: unknown): number[] | null =>
  Array.isArray(v) && v.every((x) => typeof x === "number" && Number.isFinite(x)) ? (v as number[]) : null;
const rec = (v: unknown): Record<string, unknown> | null =>
  v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

/** The parts of a self-heating result the page draws, or null when the result has another shape. */
export function parseSelfHeating(result: Record<string, unknown> | null): SelfHeating | null {
  if (!result || result.schema !== "formamech.cyclic-self-heating-3d-v1") return null;
  const audit = rec(result.energy_audit);
  const heat = rec(result.heat_balance);
  const steps = rec(result.steps);
  if (!audit || !heat || !steps) return null;
  const time = nums(steps.time_s);
  const displacement = nums(steps.displacement_mm);
  const force = nums(steps.force_n);
  const meanT = nums(steps.mean_temperature_k);
  const maxT = nums(steps.max_temperature_k);
  if (!time || !displacement || !force || !meanT || !maxT) return null;
  const peakRiseK = num(result.peak_temperature_rise_k);
  const adiabaticRiseK = num(result.adiabatic_rise_per_cycle_k_max);
  const totalDissipationMj = num(result.total_dissipation_mj);
  const released = num(heat.heat_released_j);
  const stored = num(heat.stored_thermal_j);
  const loss = num(heat.convective_loss_j);
  const residualRel = num(heat.residual_rel);
  const closureError = num(audit.closure_error);
  const closureTolerance = num(audit.closure_tolerance);
  if (
    peakRiseK === null ||
    adiabaticRiseK === null ||
    totalDissipationMj === null ||
    released === null ||
    stored === null ||
    loss === null ||
    residualRel === null ||
    closureError === null ||
    closureTolerance === null
  )
    return null;
  const cycles: CycleRow[] = [];
  const rawCycles = Array.isArray(audit.cycles) ? audit.cycles : [];
  for (const raw of rawCycles) {
    const c = rec(raw);
    if (!c) continue;
    const work = num(c.external_work);
    const diss = num(c.dissipation);
    const change = num(c.stored_energy_change);
    if (work === null || diss === null || change === null) continue;
    cycles.push({
      cycle: cycles.length + 1,
      externalWork: work,
      dissipation: diss,
      storedChange: change,
      levels: nums(c.level_dissipation),
      meanTemperatureK: num(c.mean_temperature_k_at_end),
    });
  }
  return {
    steps: { time, displacement, force, meanT, maxT },
    cycles,
    peakRiseK,
    adiabaticRiseK,
    totalDissipationMj,
    audit: {
      passed: audit.passed === true,
      closureOk: audit.closure_ok === true,
      closureError,
      closureTolerance,
      secondLawOk: audit.second_law_ok === true,
      cycleClosed: audit.cycle_closed === true,
      cycleWorkOk: typeof audit.cycle_work_ok === "boolean" ? audit.cycle_work_ok : null,
      cycleWork: num(audit.cycle_work),
      levelTotals: nums(audit.level_dissipation_totals),
    },
    heat: { releasedJ: released, storedJ: stored, lossJ: loss, residualRel },
    activationK: num(result.activation_temperature_k) ?? 0,
    initialK: num(result.initial_temperature_k) ?? meanT[0] ?? 0,
    warnings: Array.isArray(result.warnings) ? result.warnings.filter((w): w is string => typeof w === "string") : [],
    scope: typeof result.scope === "string" ? result.scope : "",
  };
}

/** Share of the dissipation each relaxation level takes, as percentages that add up to 100. */
export function levelShares(levels: number[] | null): number[] | null {
  if (!levels || levels.length === 0) return null;
  const total = levels.reduce((a, b) => a + b, 0);
  if (!(total > 0)) return null;
  return levels.map((v) => (100 * v) / total);
}
