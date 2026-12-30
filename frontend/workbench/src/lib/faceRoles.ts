import type { Axis, BriefFaceDoc, DesignBriefDoc, FaceGroup, MaterialPreset, PreviewMesh } from "../api/types";
import { cyclesArguments, type CyclesDraft } from "./loadCycles";

/** What a face is for in the design brief. Faces not named are free. */
export type Role = "free" | "clamped" | "supported" | "loaded";
export type LoadMode = "force" | "pressure";

export interface FaceDraft {
  role: Role;
  mode: LoadMode;
  /** Total force on the face in N. */
  force: [number, number, number];
  /** A pin or bolt in this hole gives the force: it presses on the side it is pushed against. */
  pin: boolean;
  /** Pressure in MPa pushing into the face. */
  pressure: number;
  /** Directions a supported face holds: a pin or a roller lets the others slide. */
  fixed: Axis[];
}

export const emptyDraft = (): FaceDraft => ({
  role: "free",
  mode: "force",
  force: [0, 0, 0],
  pin: false,
  pressure: 0,
  fixed: [],
});

export type Rgb = [number, number, number];

export const ROLE_COLOR: Record<Role, Rgb> = {
  free: [0.55, 0.57, 0.65],
  clamped: [0.25, 0.55, 0.95],
  supported: [0.2, 0.75, 0.65],
  loaded: [0.95, 0.55, 0.2],
};

/** Everything a face can be painted as: its role in the brief, or what a new version of the part does with it. */
export type FacePaint = Role | "kept" | "outwards" | "inwards" | "changed" | "added";

export const FACE_COLOR: Record<FacePaint, Rgb> = {
  ...ROLE_COLOR,
  kept: [0.85, 0.75, 0.3],
  outwards: [0.85, 0.35, 0.6],
  inwards: [0.35, 0.75, 0.85],
  changed: [0.85, 0.75, 0.3],
  added: [0.85, 0.35, 0.6],
};

/** The colour of a face as CSS, for a key beside the picture. */
export const faceColorCss = (paint: FacePaint): string => `rgb(${FACE_COLOR[paint].map((c) => Math.round(c * 255)).join(",")})`;

export const ROLE_LABEL: Record<Role, string> = {
  free: "free",
  clamped: "clamped (fixed)",
  supported: "supported (pin or roller)",
  loaded: "loaded",
};

/** A face the user can recognise: its tag, kind, size, which way it looks and which side of the part it is on. */
export interface FaceInfo {
  face_tag: string;
  kind: string;
  area_mm2: number;
  centroid_mm: number[] | null;
  normal_mm: number[] | null;
  sides: string[];
  /** A round face that a pin could go through. */
  round?: boolean;
}

const KIND_LABEL: Record<string, string> = {
  planar: "plane",
  plane: "plane",
  cylindrical: "cylinder",
  cylinder: "cylinder",
  conical: "cone",
  cone: "cone",
  spherical: "sphere",
  sphere: "sphere",
  toroidal: "torus",
  torus: "torus",
};

export const kindLabel = (kind: string | undefined): string => KIND_LABEL[kind ?? ""] ?? "curved face";

const AXES = ["x", "y", "z"] as const;

/** "+x" for a normal pointing mostly along x, "" for none or a slanted one. */
export function normalLabel(n: number[] | null | undefined): string {
  if (!n || n.length !== 3) return "";
  const mags = n.map((v) => Math.abs(v));
  const k = mags.indexOf(Math.max(...mags));
  const dominant = mags[k] ?? 0;
  if (dominant < 0.95) return "";
  return `${(n[k] ?? 0) < 0 ? "−" : "+"}${AXES[k]}`;
}

/** "x min" for the tag "x_min" of the bounding-box classification. */
export const sideLabel = (side: string): string => side.replace("_", " ");

const BBOX_SIDE = /^[xyz]_(min|max)$/;

/** Faces of a preview, with the side of the bounding box they lie on. */
export function facesFromPreview(preview: PreviewMesh): FaceInfo[] {
  const sides = new Map<string, string[]>();
  for (const [side, tags] of Object.entries(preview.bbox_classification ?? {})) {
    // The classification also lists the cylindrical faces; those are not on a side of the box.
    if (!BBOX_SIDE.test(side)) continue;
    for (const tag of tags) sides.set(tag, [...(sides.get(tag) ?? []), side]);
  }
  return preview.face_groups.map((g) => ({
    face_tag: g.face_tag,
    kind: g.label ?? kindLabel(g.kind),
    area_mm2: g.area_mm2,
    centroid_mm: g.centroid_mm ?? null,
    normal_mm: g.normal_mm ?? null,
    sides: sides.get(g.face_tag) ?? [],
    round: kindLabel(g.kind) === "cylinder",
  }));
}

/** "plane · 160 mm² · faces −y" so the face can be matched to the picture. */
export function describeFace(f: FaceInfo): string {
  const parts = [f.kind, `${Number(f.area_mm2.toPrecision(3))} mm²`];
  const n = normalLabel(f.normal_mm);
  if (n) parts.push(`faces ${n}`);
  else if (f.sides.length > 0) parts.push(`on the ${f.sides.map(sideLabel).join(", ")} side`);
  return parts.join(" · ");
}

/** The workspace folder a preview file belongs to ("study_3d/geometry_3d/preview_3d.json" gives "study_3d"). */
export function workspaceOfPreview(path: string): string {
  const parts = path.split("/").filter((p) => p !== "");
  const i = parts.lastIndexOf("geometry_3d");
  const dir = i >= 0 ? parts.slice(0, i) : parts.slice(0, -1);
  return dir.length === 0 ? "." : dir.join("/");
}

/** Project-relative path of a file inside a workspace folder. */
export const inWorkspace = (workspace: string, file: string): string =>
  workspace === "." ? file : `${workspace}/${file}`;

/** For every triangle of the surface, the index of the face it belongs to (-1 when none). */
export function triangleToFace(groups: FaceGroup[], triangleCount: number): Int32Array {
  const out = new Int32Array(triangleCount).fill(-1);
  groups.forEach((g, fi) => {
    for (const t of g.triangle_indices) if (t >= 0 && t < triangleCount) out[t] = fi;
  });
  return out;
}

/** Drafts of every face, filled in from a saved brief where there is one. */
export function draftsFromBrief(faces: FaceInfo[], brief: DesignBriefDoc | null): Record<string, FaceDraft> {
  const out: Record<string, FaceDraft> = {};
  for (const f of faces) out[f.face_tag] = emptyDraft();
  if (!brief) return out;
  for (const b of brief.faces) {
    const d = out[b.face_tag];
    if (!d) continue;
    d.role = b.role;
    if (b.role === "supported") d.fixed = [...(b.fixed ?? [])];
    if (b.role === "loaded") {
      if (b.pressure_mpa !== null && b.pressure_mpa !== undefined) {
        d.mode = "pressure";
        d.pressure = b.pressure_mpa;
      } else if (b.force_n && b.force_n.length === 3) {
        d.mode = "force";
        d.force = [b.force_n[0] ?? 0, b.force_n[1] ?? 0, b.force_n[2] ?? 0];
        d.pin = b.pin === true;
      }
    }
  }
  return out;
}

export interface MaterialDraft {
  /** Preset id, or "custom" for numbers typed in. */
  preset: string;
  youngs_modulus_mpa: number;
  poisson_ratio: number;
  allowable_von_mises_mpa: number;
  density_g_per_cm3: number;
  name: string;
}

export function materialFromPreset(id: string, preset: MaterialPreset): MaterialDraft {
  return {
    preset: id,
    name: preset.name,
    youngs_modulus_mpa: preset.youngs_modulus_mpa,
    poisson_ratio: preset.poisson_ratio,
    allowable_von_mises_mpa: preset.allowable_von_mises_mpa,
    density_g_per_cm3: preset.density_g_per_cm3,
  };
}

/** The preset a saved material matches, or "custom". */
export function presetIdOf(material: MaterialPreset, presets: Record<string, MaterialPreset>): string {
  for (const [id, p] of Object.entries(presets)) {
    if (
      p.youngs_modulus_mpa === material.youngs_modulus_mpa &&
      p.poisson_ratio === material.poisson_ratio &&
      p.allowable_von_mises_mpa === material.allowable_von_mises_mpa
    ) {
      return id;
    }
  }
  return "custom";
}

export type BriefArgs =
  | { ok: true; args: Record<string, unknown> }
  | { ok: false; error: string };

const finite = (v: number) => Number.isFinite(v);

/** Arguments of cad.set_design_brief_3d from what the user filled in, or the first thing they still have to fix. */
export function briefArguments(input: {
  workspace: string;
  drafts: Record<string, FaceDraft>;
  material: MaterialDraft;
  safetyFactor: number;
  /** Null when the load comes a few times only. */
  cycles?: CyclesDraft | null;
}): BriefArgs {
  const { drafts, material, safetyFactor } = input;
  const faces: Record<string, unknown>[] = [];
  let clamped = 0;
  let loaded = 0;
  for (const [tag, d] of Object.entries(drafts)) {
    if (d.role === "clamped") {
      clamped += 1;
      faces.push({ face_tag: tag, role: "clamped" });
    } else if (d.role === "supported") {
      const held = (["x", "y", "z"] as const).filter((a) => d.fixed.includes(a));
      if (held.length === 0) return { ok: false, error: `Face ${tag}: tick the directions the support holds.` };
      if (held.length === 3) return { ok: false, error: `Face ${tag}: a support that holds x, y and z is a clamp; clamp it instead.` };
      clamped += 1;
      faces.push({ face_tag: tag, role: "supported", fixed: held });
    } else if (d.role === "loaded") {
      loaded += 1;
      if (d.mode === "pressure") {
        if (!finite(d.pressure) || d.pressure === 0) {
          return { ok: false, error: `Face ${tag}: enter a pressure other than zero.` };
        }
        faces.push({ face_tag: tag, role: "loaded", pressure_mpa: d.pressure });
      } else {
        if (!d.force.every(finite) || d.force.every((v) => v === 0)) {
          return { ok: false, error: `Face ${tag}: enter a force other than zero.` };
        }
        faces.push({ face_tag: tag, role: "loaded", force_n: [...d.force], ...(d.pin ? { pin: true } : {}) });
      }
    }
  }
  if (clamped === 0) return { ok: false, error: "Clamp or support at least one face, so the part cannot move freely." };
  if (loaded === 0) return { ok: false, error: "Load at least one face." };
  if (!(material.youngs_modulus_mpa >= 1)) return { ok: false, error: "Young's modulus must be at least 1 MPa." };
  if (!(material.poisson_ratio >= 0 && material.poisson_ratio <= 0.49)) {
    return { ok: false, error: "Poisson's ratio must be between 0 and 0.49." };
  }
  if (!(material.allowable_von_mises_mpa > 0)) {
    return { ok: false, error: "The allowable von Mises stress must be above zero." };
  }
  if (!(safetyFactor >= 1 && safetyFactor <= 20)) {
    return { ok: false, error: "The safety factor target must be between 1 and 20." };
  }
  const cycles = input.cycles ? cyclesArguments(input.cycles) : null;
  if (cycles && !cycles.ok) return cycles;
  const mat: Record<string, unknown> =
    material.preset !== "custom"
      ? { preset: material.preset, allowable_von_mises_mpa: material.allowable_von_mises_mpa }
      : {
          name: material.name || "custom material",
          youngs_modulus_mpa: material.youngs_modulus_mpa,
          poisson_ratio: material.poisson_ratio,
          density_g_per_cm3: material.density_g_per_cm3,
          allowable_von_mises_mpa: material.allowable_von_mises_mpa,
        };
  return {
    ok: true,
    args: {
      workspace_dir: input.workspace,
      faces,
      material: mat,
      safety_factor_target: safetyFactor,
      ...(cycles ? { load_cycles: cycles.args } : {}),
    },
  };
}

export interface LoadArrow {
  /** Where the arrow points to, in mm. */
  at: number[];
  /** Unit direction of the load. */
  dir: number[];
  /** Larger loads draw longer, between 0.4 and 1. */
  weight: number;
}

const norm3 = (v: number[]) => Math.hypot(v[0] ?? 0, v[1] ?? 0, v[2] ?? 0);

/**
 * One arrow per loaded face so a wrong sign shows up in the picture before it shows up in a result.
 * A force points the way it pushes; a pressure pushes into the face, against its outward normal.
 */
export function loadArrows(faces: FaceInfo[], drafts: Record<string, FaceDraft>): LoadArrow[] {
  const raw: { at: number[]; dir: number[]; size: number }[] = [];
  for (const f of faces) {
    const d = drafts[f.face_tag];
    if (!d || d.role !== "loaded" || !f.centroid_mm) continue;
    let vec: number[] | null = null;
    let size = 0;
    if (d.mode === "force") {
      vec = d.force;
      size = norm3(d.force);
    } else if (f.normal_mm) {
      vec = f.normal_mm.map((v) => -v * Math.sign(d.pressure));
      size = Math.abs(d.pressure) * f.area_mm2;
    }
    if (!vec || size <= 0) continue;
    const n = norm3(vec);
    if (n <= 0) continue;
    raw.push({ at: f.centroid_mm, dir: vec.map((v) => v / n), size });
  }
  const biggest = Math.max(...raw.map((r) => r.size), 0);
  return raw.map((r) => ({ at: r.at, dir: r.dir, weight: biggest > 0 ? 0.4 + 0.6 * (r.size / biggest) : 1 }));
}

/** The brief's face rows as the server stores them (for tests and for showing what was saved). */
export const briefFaceSummary = (faces: BriefFaceDoc[]): string => {
  const c = faces.filter((f) => f.role === "clamped").length;
  const l = faces.filter((f) => f.role === "loaded").length;
  const s = faces.filter((f) => f.role === "supported").length;
  return s > 0 ? `${c} clamped, ${s} supported, ${l} loaded` : `${c} clamped, ${l} loaded`;
};

/** Material presets the capability offers, read from its input schema so the numbers have one source. */
export function presetsFromSchema(schema: Record<string, unknown> | undefined): Record<string, MaterialPreset> {
  const props = (schema?.properties ?? {}) as Record<string, { properties?: Record<string, { "x-presets"?: unknown }> }>;
  const raw = props.material?.properties?.preset?.["x-presets"];
  if (!raw || typeof raw !== "object") return {};
  const out: Record<string, MaterialPreset> = {};
  for (const [id, p] of Object.entries(raw as Record<string, MaterialPreset>)) {
    if (typeof p?.youngs_modulus_mpa === "number" && typeof p.allowable_von_mises_mpa === "number") out[id] = p;
  }
  return out;
}
