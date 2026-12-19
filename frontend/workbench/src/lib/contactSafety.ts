/** Results of the robot's effective mass, the contact pressure pre-check and the pad redesign. */

export interface EffectiveMass {
  schema: "formamech.robot-effective-mass-v1";
  robot: string;
  model_sha256: string;
  tool_link: string;
  joint_positions: number[];
  joint_units: string[];
  direction: number[];
  point_offset_mm: number[];
  payload_kg: number;
  effective_mass_kg: number;
  mounted_parts: string[];
  robot_file: string;
  receipt_sha256: string;
  scope: string;
}

export interface BodyRegion {
  name: string;
  max_force_n: number;
  max_pressure_n_per_cm2: number;
  transient_factor: number;
  effective_mass_kg: number;
  spring_constant_n_per_mm: number;
  layer_youngs_modulus_mpa: number;
  layer_thickness_mm: number;
  layer_poisson_ratio: number;
  source: string;
}

export type Verdict = "pass" | "fail" | "beyond_solved_range";

export interface ContactRow {
  position: string;
  region: string;
  transient: {
    peak_force_n: number;
    peak_pressure_n_per_cm2: number;
    force_limit_n: number;
    pressure_limit_n_per_cm2: number;
    energy_mj: number;
    reduced_mass_kg: number;
    extrapolated: boolean;
    verdict: Verdict;
  };
  quasi_static?: {
    force_n: number;
    peak_pressure_n_per_cm2: number;
    force_limit_n: number;
    pressure_limit_n_per_cm2: number;
    extrapolated: boolean;
    verdict: Verdict;
  };
  max_speed_mm_s: number;
  max_speed_is_lower_bound: boolean;
  limited_by: "force" | "pressure";
}

export interface RegionSummary {
  verdict: "pass" | "fail" | "unresolved";
  worst_position: string;
  worst_pressure_ratio: number;
  max_speed_mm_s: number;
  max_speed_position: string;
  max_speed_is_lower_bound: boolean;
  failing_positions: string[];
}

export interface ContactCurveDoc {
  label: string;
  depths_mm: number[];
  forces_n: number[];
  peak_pressures_n_per_cm2: number[];
  contact_areas_mm2: number[];
  wall_time_s: number;
  failed_depth_mm: number | null;
  failure_reason: string;
  solves: number;
}

export interface Unsolved {
  region: string;
  failed_depth_mm: number | null;
  reason: string;
  /** The call's time ran out before this region was solved (or solved fully). */
  out_of_time?: boolean;
}

export type ZoneId = "face" | "edges_a" | "edges_b" | "corners";

export interface PadSpec {
  youngs_modulus_mpa: number;
  thickness_mm: number;
  poisson_ratio: number;
}

export interface ToolSpec {
  size_mm: number[];
  axes: string[];
  edge_radius_mm: number;
  pad: PadSpec | null;
}

export interface FaceSpec {
  tag: string;
  normal: string;
  in_plane_axes: string[];
  size_mm: number[];
}

export interface ContactCheck {
  schema: "formamech.contact-pressure-check-v1";
  verdict: "pass" | "fail" | "unresolved";
  summary: Record<string, RegionSummary>;
  tool: ToolSpec;
  zones: Record<ZoneId, string>;
  regions: { region: string; curves: ContactCurveDoc[]; rows: ContactRow[]; unsolved: Unsolved[]; fem_solves: number; mesh_nodes: number }[];
  rows: ContactRow[];
  unsolved: Unsolved[];
  fem_solves: number;
  out_of_time?: boolean;
  face: FaceSpec;
  body_regions: BodyRegion[];
  collision: {
    robot_effective_mass_kg: number;
    speed_mm_s: number;
    clamp_force_n: number | null;
    robot_mass_from: { from: "given" | "robot"; effective_mass_kg: number; robot_file?: string };
  };
  mesh_sha256: string;
  workspace_dir: string;
  brief_sha256: string | null;
  claim_level: "numerical";
  scope: string;
  remaining_measurements: string[];
  receipt_sha256: string;
  files: string[];
}

export interface DesignCandidate {
  edge_radius_mm: number;
  pad: PadSpec | null;
  regions_checked: string[];
  rows: ContactRow[];
  unsolved: Unsolved[];
  fem_solves: number;
  passes: boolean;
  summary: Record<string, RegionSummary>;
  out_of_time?: boolean;
  from_earlier_run?: boolean;
}

export interface PadDesign {
  schema: "formamech.contact-pad-design-v1";
  candidates_tried: DesignCandidate[];
  found: boolean;
  design: DesignCandidate | null;
  change: "pad" | "edge_radius" | null;
  fem_solves: number;
  /** The call stopped starting changes when its time ran short; ``not_tried`` is what is left. */
  out_of_time?: boolean;
  not_tried?: { edge_radius_mm: number; pad: PadSpec | null }[];
  continued_from_earlier_run?: boolean;
  step?: { written: boolean; reason?: string; volume_mm3?: number; path?: string; edge_radius_mm?: number };
  check_receipt_sha256: string;
  face: FaceSpec;
  tool: ToolSpec;
  speed_mm_s: number;
  claim_level: "numerical";
  scope: string;
  remaining_measurements: string[];
  receipt_sha256: string;
  files: string[];
}

const hasSchema = (r: unknown, schema: string): boolean =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === schema;

export const isEffectiveMass = (r: unknown): r is EffectiveMass => hasSchema(r, "formamech.robot-effective-mass-v1");
export const isContactCheck = (r: unknown): r is ContactCheck => hasSchema(r, "formamech.contact-pressure-check-v1");
export const isPadDesign = (r: unknown): r is PadDesign => hasSchema(r, "formamech.contact-pad-design-v1");

export const VERDICT_TEXT: Record<Verdict | RegionSummary["verdict"], string> = {
  pass: "within your limits",
  fail: "over your limits",
  beyond_solved_range: "beyond the solved range",
  unresolved: "not settled",
};

export function verdictTone(v: Verdict | RegionSummary["verdict"]): "ok" | "refused" | "unverified" {
  if (v === "pass") return "ok";
  if (v === "fail") return "refused";
  return "unverified";
}

/** The worse of a row's two cases, so one marker per position can say how it fared. */
export function rowVerdict(row: ContactRow): Verdict {
  const all = [row.transient.verdict, row.quasi_static?.verdict].filter((v): v is Verdict => v !== undefined);
  if (all.includes("fail")) return "fail";
  if (all.includes("beyond_solved_range")) return "beyond_solved_range";
  return "pass";
}

/** Each zone's worst verdict over all body regions, keyed by zone id, for the face map. */
export function zoneVerdicts(rows: ContactRow[], zones: Record<ZoneId, string>): Partial<Record<ZoneId, Verdict>> {
  const rank: Record<Verdict, number> = { pass: 0, beyond_solved_range: 1, fail: 2 };
  const idOf = new Map(Object.entries(zones).map(([id, label]) => [label, id as ZoneId]));
  const out: Partial<Record<ZoneId, Verdict>> = {};
  for (const row of rows) {
    const id = idOf.get(row.position);
    if (id === undefined) continue;
    const v = rowVerdict(row);
    const prev = out[id];
    if (prev === undefined || rank[v] > rank[prev]) out[id] = v;
  }
  return out;
}

/** Where each zone's markers sit on the face, as fractions (0..1) along its two axes. */
export const ZONE_POINTS: Record<ZoneId, [number, number][]> = {
  face: [[0.5, 0.5]],
  edges_a: [
    [0, 0.5],
    [1, 0.5],
  ],
  edges_b: [
    [0.5, 0],
    [0.5, 1],
  ],
  corners: [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ],
};

/** "Pad 3 mm, 2 MPa, edges 2 mm" or "Edges rounded to 2 mm". */
export function changeText(c: { edge_radius_mm: number; pad: PadSpec | null }): string {
  if (c.pad) return `Pad ${c.pad.thickness_mm} mm thick, ${c.pad.youngs_modulus_mpa} MPa, on edges of ${c.edge_radius_mm} mm`;
  return `Edges rounded to ${c.edge_radius_mm} mm`;
}
