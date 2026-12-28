import type { UiSchema } from "@rjsf/utils";
import { humanize } from "./run";

/**
 * Engineering labels for schema-generated forms. Capability schemas are written for agents, so their
 * property names carry the unit as a suffix (`youngs_modulus_mpa`). A person needs "Young's modulus
 * (MPa)". This layer turns names into labels with units, hides plumbing fields, and shows defaults.
 */

// Longest suffix first, so `_n_s_per_m` wins over `_per_m` and `_m`.
const UNIT_SUFFIXES: [string, string][] = [
  ["_n_s_per_m", "N·s/m"],
  ["_w_per_mm2_k", "W/(mm²·K)"],
  ["_w_per_mm_k", "W/(mm·K)"],
  ["_mj_per_t_k", "mJ/(t·K)"],
  ["_t_per_mm3", "t/mm³"],
  ["_g_per_cm3", "g/cm³"],
  ["_n_per_mm", "N/mm"],
  ["_n_per_m", "N/m"],
  ["_w_per_nm2", "W/(N·m)²"],
  ["_nm_per_a", "N·m/A"],
  ["_k_per_w", "K/W"],
  ["_ohm", "Ω"],
  ["_j_per_k", "J/K"],
  ["_per_k", "1/K"],
  ["_mm_per_s", "mm/s"],
  ["_mm_s", "mm/s"],
  ["_rad_per_s", "rad/s"],
  ["_per_s", "1/s"],
  ["_mpa", "MPa"],
  ["_gpa", "GPa"],
  ["_kpa", "kPa"],
  ["_pa", "Pa"],
  ["_mm2", "mm²"],
  ["_mm3", "mm³"],
  ["_mm", "mm"],
  ["_um", "µm"],
  ["_microstrain", "µε"],
  ["_ms", "ms"],
  ["_s", "s"],
  ["_hz", "Hz"],
  ["_kg", "kg"],
  ["_n_mm", "N·mm"],
  ["_nmm", "N·mm"],
  ["_n", "N"],
  ["_deg", "°"],
  ["_rad", "rad"],
  ["_celsius", "°C"],
  ["_degc", "°C"],
  ["_w", "W"],
  ["_percent", "%"],
];

// Words that humanize() would get wrong.
const WORDS: Record<string, string> = {
  youngs: "Young's",
  poisson: "Poisson's",
  fem: "FEM",
  mpc: "MPC",
  fmu: "FMU",
  step: "STEP",
  stl: "STL",
  ood: "OOD",
  lora: "LoRA",
  sha256: "SHA-256",
  xyz: "x, y, z",
  "3d": "3D",
  "2d": "2D",
  ros2: "ROS 2",
  dic: "DIC",
  cbf: "CBF",
  fbg: "FBG",
  j2: "J2",
  id: "ID",
  iters: "iterations",
};

/** Fields the server fills in from the open project; asking a person for them only invites mistakes. */
const PLUMBING = new Set(["workspace_dir", "workspace", "workspace_root", "session_dir"]);

export function unitOf(name: string): { base: string; unit: string | null } {
  // A multiplier between units has none itself (`torque_unit_scale_to_n_mm`).
  if (name.includes("_scale_to_")) return { base: name, unit: null };
  // A lone `k` is often a count or a gain, so it is kelvin only after a temperature.
  if (/_(temperature|temp|rise)_k$/.test(name)) return { base: name.slice(0, -2), unit: "K" };
  for (const [suffix, unit] of UNIT_SUFFIXES) {
    if (name.endsWith(suffix) && name.length > suffix.length) return { base: name.slice(0, -suffix.length), unit };
  }
  return { base: name, unit: null };
}

/** How a registry unit symbol reads in a label. */
const DISPLAY: Record<string, string> = { deg: "°" };

/** `youngs_modulus_mpa` → `Young's modulus (MPa)`; `poisson_ratio` → `Poisson's ratio`. */
export function fieldLabel(name: string, title?: string, serverUnit?: string): string {
  const parsed = unitOf(name);
  const base = parsed.base;
  // The harness's unit for the argument wins over the guess from its name.
  const unit = serverUnit !== undefined ? (DISPLAY[serverUnit] ?? serverUnit) : parsed.unit;
  let label: string;
  if (title && title.trim() && title !== name) label = title.trim();
  else {
    const words = base.split("_").filter(Boolean).map((w) => WORDS[w.toLowerCase()] ?? w.toLowerCase());
    label = humanize(words.join(" "));
  }
  if (unit && !label.includes(`(${unit})`)) label = `${label} (${unit})`;
  return label;
}

/** What the values of a choice are called, where their own names would not tell. */
const CHOICES: Record<string, Record<string, string>> = {
  crack_model: {
    cohesive: "Cohesive: starts at the tensile strength",
    at1: "Brittle with an elastic start (AT1)",
    at2: "Classic brittle (AT2)",
  },
  tension_split: {
    spectral: "Stretched directions (spectral)",
    volumetric_deviatoric: "Growth in volume, and shear",
  },
  method: {
    staggered: "In turn (staggered)",
    monolithic: "Both at once (monolithic BFGS)",
  },
  trained_start: {
    auto: "Yes, when it was taught this part",
    off: "No",
  },
  task: {
    move: "A move of the arm",
    walk: "A walk",
  },
  tool_shape: {
    ball: "Ball",
    roller: "Roller",
    round_punch: "Round punch",
    block: "Block",
    plate: "Plate, larger than the part",
    part: "Another part of the project",
  },
};

function formatDefault(value: unknown): string | null {
  if (value === undefined || value === null) return null;
  if (typeof value === "number" || typeof value === "string" || typeof value === "boolean") return String(value);
  if (Array.isArray(value) && value.every((v) => typeof v === "number" || typeof v === "string")) return value.join(", ");
  return null;
}

type PropDef = {
  type?: string | string[];
  title?: string;
  default?: unknown;
  enum?: unknown[];
  maxLength?: number;
  items?: Record<string, unknown> & { type?: string; title?: string; enum?: unknown[] };
  minItems?: number;
  maxItems?: number;
};

/** Schema key beside an `enum`: what its values are called, `{value: name}`. */
const VALUE_NAMES = "x-labels";

/** Text of more than a line or two gets room to write. */
const LONG_TEXT = 1000;

/** Switches that are on or off by the material when nobody sets them. */
const BY_MATERIAL = new Set(["ductile", "large_strains", "with_yielding"]);

/** Label for one item of a fixed-length array, such as the x, y and z of a stiffness. */
function itemLabels(name: string, def: PropDef): string[] | null {
  const n = def.maxItems;
  if (!n || def.minItems !== n) return null;
  if (n === 3 && /xyz|aim|axis|direction/.test(name)) return ["x", "y", "z"];
  if (n === 2 && /range|bounds|interval/.test(name)) return ["low", "high"];
  if (n === 2 && /min_max|minmax/.test(name)) return ["min", "max"];
  return null;
}

/**
 * uiSchema with a label and unit for every property, plumbing fields hidden, and each default shown
 * as the placeholder, so an empty field says what it will use. Merges over `base` (for example the
 * project file picker).
 */
export function labelledUiSchema(
  schema: Record<string, unknown>,
  base: UiSchema = {},
  units: Record<string, { unit: string }> = {},
): UiSchema {
  const props = (schema["properties"] ?? {}) as Record<string, PropDef>;
  const required = new Set((schema["required"] ?? []) as string[]);
  const ui: UiSchema = { ...base };
  for (const [name, def] of Object.entries(props)) {
    const own = (ui[name] ?? {}) as Record<string, unknown>;
    if (PLUMBING.has(name)) {
      ui[name] = { ...own, "ui:widget": "hidden" };
      continue;
    }
    const serverUnit = units[name]?.unit;
    const entry: Record<string, unknown> = { ...own, "ui:title": fieldLabel(name, def.title, serverUnit) };
    const shown = formatDefault(def.default);
    if (shown !== null && def.type !== "boolean" && !def.enum && own["ui:placeholder"] === undefined)
      entry["ui:placeholder"] = `Default: ${shown}`;
    if (BY_MATERIAL.has(name) && def.type === "boolean" && def.default === undefined) entry["ui:widget"] = "ByMaterial";
    const called = CHOICES[name];
    if (called && def.enum) entry["ui:enumNames"] = def.enum.map((v) => called[String(v)] ?? String(v));
    if (def.type === "string" && (def.maxLength ?? 0) >= LONG_TEXT) {
      entry["ui:widget"] = "textarea";
      entry["ui:options"] = { rows: 2 };
    }
    const types = Array.isArray(def.type) ? def.type : [def.type];
    const names = def.items?.[VALUE_NAMES] as Record<string, string> | undefined;
    if (names && def.items?.enum) {
      entry["ui:widget"] = "checkboxes";
      entry["ui:options"] = { inline: true };
      entry["ui:enumNames"] = def.items.enum.map((v) => names[String(v)] ?? String(v));
    } else if (types.includes("array") && def.items?.title) {
      // Rows that have a name and fields of their own, such as requirements.
      const { title, ...item } = def.items;
      const fields = labelledUiSchema(item);
      entry["ui:options"] = { orderable: false, addText: `Add ${title.toLowerCase()}` };
      entry["ui:classNames"] = "array-rows";
      entry["items"] = (_item: unknown, index: number) => ({ ...fields, "ui:title": `${title} ${index + 1}` });
    } else if (types.includes("array")) {
      const labels = itemLabels(name, def);
      const unit = serverUnit !== undefined ? (DISPLAY[serverUnit] ?? serverUnit) : unitOf(name).unit;
      entry["ui:options"] = { orderable: false };
      entry["items"] = (_item: unknown, index: number) => ({
        "ui:title": `${labels?.[index] ?? `Value ${index + 1}`}${unit ? ` (${unit})` : ""}`,
      });
      // A short fixed-length vector (a point, a range, a state) reads best on one row.
      const fixed = def.maxItems !== undefined && def.minItems === def.maxItems && def.maxItems <= 4;
      if (labels || fixed) entry["ui:classNames"] = "array-inline";
      // A fixed-length vector that is always there has nothing to add or remove. One that may be left
      // out starts empty, so its values can be added.
      if (fixed && (required.has(name) || def.default !== undefined)) entry["ui:options"] = { orderable: false, addable: false, removable: false };
    }
    ui[name] = entry;
  }
  return ui;
}

// Result fields whose names do not carry their unit. Mesh coordinates are millimetres, so is displacement.
const FIELD_NAMES: Record<string, [string, string | null]> = {
  displacement: ["Displacement magnitude", "mm"],
  von_mises_mpa: ["Von Mises stress", "MPa"],
  von_mises: ["Von Mises stress", null],
  temperature_c: ["Temperature", "°C"],
  temperature: ["Temperature", null],
  plastic_strain: ["Plastic strain", null],
  softening: ["Softening", null],
  contact_pressure_mpa: ["Contact pressure", "MPa"],
  damage: ["Damage (1 is broken)", null],
  strength_used: ["Share of the strength used", null],
  opening_stress_mpa: ["Stress that opens a crack, when it breaks", "MPa"],
  ductility_used: ["Share of the ductility used (1 is where it tears)", null],
  speed_mm_per_s: ["Speed", "mm/s"],
};

/** A result field for the viewer picker and legend: `nodal_von_mises_mpa` → "Von Mises stress", "MPa". */
export function fieldTitle(name: string): { label: string; unit: string | null } {
  const bare = name.replace(/^(nodal|element|cell|node)_/, "");
  const known = FIELD_NAMES[bare];
  if (known) return { label: known[0], unit: known[1] };
  const { base, unit } = unitOf(bare);
  return { label: fieldLabel(base), unit };
}
