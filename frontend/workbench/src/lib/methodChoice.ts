import { ApiError, api } from "../api/client";
import { inWorkspace } from "./faceRoles";

export const CHOOSE_METHOD = "surrogate.choose_method_3d";

/** Every way of answering many loads, by the name a person reads. */
export const METHOD_NAMES: Record<string, string> = {
  fem: "Solve every load with FEM",
  accelerated_fem: "FEM started from a prediction",
  interpolation: "Interpolation between solved loads",
  reduced_order_model: "Reduced-order model",
  neural_operator: "Neural operator",
};

export interface MethodRow {
  method: string;
  admissible: boolean;
  why_not: string;
  chosen: boolean;
  /** How far it is from the solver at most, as a share. `null` for the solver, and for what was not measured. */
  band: number | null;
  seconds_per_load: number | null;
  total_seconds: number | null;
  solves_for_all_loads: number | null;
}

export interface MethodChoiceDoc {
  question: "other_loads" | "other_shapes";
  expected_loads: number;
  tolerance: number;
  /** Share of loads an error band holds for, and how sure that is. No confidence for shapes. */
  coverage: number;
  confidence: number | null;
  chosen: string;
  methods: MethodRow[];
  solves: number;
  meaning: string;
  warnings: string[];
  limits: string[];
}

/** The choice that the project keeps for a part, or `null` when none was made. */
export async function keptChoice(workspace: string): Promise<MethodChoiceDoc | null> {
  try {
    return await api.artifactJson<MethodChoiceDoc>(inWorkspace(workspace, "part_answers_3d/method_choice.json"));
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  }
}
