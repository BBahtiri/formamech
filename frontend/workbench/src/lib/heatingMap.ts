import { ApiError, api } from "../api/client";
import { inWorkspace } from "./faceRoles";
import type { Estimate } from "./partLoads";

export const MAP_HEATING = "surrogate.map_self_heating_3d";
export const PREDICT_HEATING = "surrogate.predict_self_heating_3d";

export interface HeatingMapDoc {
  coverage: number;
  confidence: number;
  test_runs: number;
  learned_runs: number;
  /** Half width of each error band, as a share of the value. */
  quantities: Record<string, number>;
  within: { strain_from: number; strain_to: number; frequency_from_hz: number; frequency_to_hz: number };
  setup: Record<string, unknown>;
  map_sha256: string;
}

export interface HeatingMapReport {
  meaning: string;
  warnings: string[];
  limits: string[];
  map: HeatingMapDoc;
  grid: { peak_strain: number[]; frequency_hz: number[]; peak_temperature_rise_k: number[][] };
  report: {
    learned_runs: number;
    test_runs: number;
    seconds: number;
    gaps: { peak_strain: number; frequency_hz: number; peak_temperature_rise_k: number; total_dissipation_mj: number }[];
  };
}

export interface HeatingAnswer {
  name: string;
  peak_strain: number;
  frequency_hz: number;
  answered_by: "model" | "solver" | "nobody";
  doubts: string[];
  quantities: Record<string, Estimate> | null;
  stays_cool_enough: { passed: boolean | null; largest_strain: number | null; at_least: boolean } | null;
}

export interface HeatingAnswers {
  workspace_dir: string;
  allowed_rise_k: number | null;
  loads: HeatingAnswer[];
  counts: { from_model: number; solved: number; unanswered: number };
  fields_npz: string | null;
  meaning: string;
  warnings?: string[];
  limits: string[];
}

/** The map of a part, or `null` when none was made. */
export async function heatingMap(workspace: string): Promise<HeatingMapDoc | null> {
  try {
    return await api.artifactJson<HeatingMapDoc>(inWorkspace(workspace, "heating_map_3d/heating_map.json"));
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  }
}

const SWEEP = 21;
const tidy = (v: number) => Number(v.toPrecision(6));

/** The load that is asked about, then the same stretch at other frequencies for the curve. */
export function askedHeating(strain: number, frequency: number, within: HeatingMapDoc["within"]): Record<string, unknown>[] {
  const { frequency_from_hz: from, frequency_to_hz: to } = within;
  const loads: Record<string, unknown>[] = [{ name: "this load", peak_strain: strain, frequency_hz: frequency }];
  for (let i = 0; i < SWEEP; i++) {
    // Rounding must not carry an end out of the range.
    const at = i === 0 ? from : i === SWEEP - 1 ? to : tidy(from * (to / from) ** (i / (SWEEP - 1)));
    loads.push({ name: `${Number(at.toPrecision(3))} Hz`, peak_strain: strain, frequency_hz: at });
  }
  return loads;
}
