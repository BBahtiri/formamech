import { describe, expect, it } from "vitest";
import type { DesignBriefDoc, PreviewMesh } from "../api/types";
import {
  briefArguments,
  describeFace,
  draftsFromBrief,
  emptyDraft,
  facesFromPreview,
  inWorkspace,
  loadArrows,
  materialFromPreset,
  normalLabel,
  presetIdOf,
  presetsFromSchema,
  triangleToFace,
  workspaceOfPreview,
  type FaceDraft,
  type FaceInfo,
} from "../lib/faceRoles";

const steel = {
  name: "Structural steel S355",
  youngs_modulus_mpa: 210000,
  poisson_ratio: 0.3,
  density_g_per_cm3: 7.85,
  allowable_von_mises_mpa: 355,
};

const preview: PreviewMesh = {
  nodes_mm: [],
  triangles: [[0, 1, 2], [0, 2, 3], [4, 5, 6]],
  face_groups: [
    { face_tag: "face-0001", area_mm2: 64, triangle_indices: [0, 1], centroid_mm: [0, 4, 4], normal_mm: [-1, 0, 0], kind: "planar" },
    { face_tag: "face-0002", area_mm2: 160.4, triangle_indices: [2] },
  ],
  bbox_classification: { x_min: ["face-0001"], z_max: ["face-0002"] },
  node_count: 7,
  cell_count: 1,
};

const draft = (patch: Partial<FaceDraft>): FaceDraft => ({ ...emptyDraft(), ...patch });

describe("workspaceOfPreview", () => {
  it("names the folder above geometry_3d", () => {
    expect(workspaceOfPreview("study_3d/geometry_3d/preview_3d.json")).toBe("study_3d");
    expect(workspaceOfPreview("a/b/geometry_3d/preview_3d.json")).toBe("a/b");
    expect(workspaceOfPreview("geometry_3d/preview_3d.json")).toBe(".");
    expect(inWorkspace(".", "design_brief_3d.json")).toBe("design_brief_3d.json");
    expect(inWorkspace("study_3d", "design_brief_3d.json")).toBe("study_3d/design_brief_3d.json");
  });
});

describe("faces of a preview", () => {
  it("maps triangles to faces and leaves unassigned ones at -1", () => {
    expect(Array.from(triangleToFace(preview.face_groups, 4))).toEqual([0, 0, 1, -1]);
  });

  it("describes a face so it can be matched to the picture", () => {
    const [a, b] = facesFromPreview(preview) as [FaceInfo, FaceInfo];
    expect(describeFace(a)).toBe("plane · 64 mm² · faces −x");
    // An older preview has no normal, so the side of the bounding box stands in.
    expect(describeFace(b)).toBe("curved face · 160 mm² · on the z max side");
  });

  it("does not call a cylinder a side of the bounding box", () => {
    const mesh = {
      ...preview,
      face_groups: [{ face_tag: "face-0007", area_mm2: 197, triangle_indices: [], kind: "cylindrical" }],
      bbox_classification: { x_min: [], cylindrical: ["face-0007"] },
    } as unknown as typeof preview;
    const [cyl] = facesFromPreview(mesh) as [FaceInfo];
    expect(cyl.sides).toEqual([]);
    expect(describeFace(cyl)).toBe("cylinder · 197 mm²");
  });

  it("names the axis of a normal only when it clearly points along one", () => {
    expect(normalLabel([0, 0.999, 0])).toBe("+y");
    expect(normalLabel([0, 0, -1])).toBe("−z");
    expect(normalLabel([0.7, 0.7, 0])).toBe("");
    expect(normalLabel(null)).toBe("");
  });
});

describe("briefArguments", () => {
  const material = materialFromPreset("steel-s355", steel);
  const base = {
    workspace: "study_3d",
    material,
    safetyFactor: 1.5,
    drafts: {
      "face-0001": draft({ role: "clamped" }),
      "face-0002": draft({ role: "loaded", force: [0, 0, -500] }),
      "face-0003": emptyDraft(),
    },
  };

  it("lists only the clamped and loaded faces, free ones stay out", () => {
    const out = briefArguments(base);
    expect(out).toEqual({
      ok: true,
      args: {
        workspace_dir: "study_3d",
        faces: [
          { face_tag: "face-0001", role: "clamped" },
          { face_tag: "face-0002", role: "loaded", force_n: [0, 0, -500] },
        ],
        material: { preset: "steel-s355", allowable_von_mises_mpa: 355 },
        safety_factor_target: 1.5,
      },
    });
  });

  it("sends a pressure as a pressure and custom numbers as numbers", () => {
    const out = briefArguments({
      ...base,
      material: { ...material, preset: "custom", name: "my alloy" },
      drafts: { ...base.drafts, "face-0002": draft({ role: "loaded", mode: "pressure", pressure: 2.5 }) },
    });
    expect(out.ok && out.args.faces).toContainEqual({ face_tag: "face-0002", role: "loaded", pressure_mpa: 2.5 });
    expect(out.ok && out.args.material).toEqual({
      name: "my alloy",
      youngs_modulus_mpa: 210000,
      poisson_ratio: 0.3,
      density_g_per_cm3: 7.85,
      allowable_von_mises_mpa: 355,
    });
  });

  it("sends a pin or roller with the directions it holds, and counts it as holding the part", () => {
    const out = briefArguments({
      ...base,
      drafts: {
        "face-0001": draft({ role: "supported", fixed: ["z", "y"] }),
        "face-0002": draft({ role: "loaded", force: [0, 0, -500] }),
      },
    });
    expect(out.ok && out.args.faces).toContainEqual({ face_tag: "face-0001", role: "supported", fixed: ["y", "z"] });
    const none = briefArguments({ ...base, drafts: { ...base.drafts, "face-0001": draft({ role: "supported" }) } });
    expect(none).toMatchObject({ ok: false, error: expect.stringMatching(/directions the support holds/) });
    const all = briefArguments({ ...base, drafts: { ...base.drafts, "face-0001": draft({ role: "supported", fixed: ["x", "y", "z"] }) } });
    expect(all).toMatchObject({ ok: false, error: expect.stringMatching(/clamp it instead/) });
  });

  it("names the first thing still missing", () => {
    const no = (patch: object) => briefArguments({ ...base, ...patch });
    expect(no({ drafts: { a: draft({ role: "loaded", force: [0, 0, 1] }) } })).toMatchObject({ ok: false, error: expect.stringMatching(/Clamp or support at least one/) });
    expect(no({ drafts: { a: draft({ role: "clamped" }) } })).toMatchObject({ ok: false, error: expect.stringMatching(/Load at least one/) });
    expect(no({ drafts: { ...base.drafts, "face-0002": draft({ role: "loaded" }) } })).toMatchObject({ ok: false, error: expect.stringMatching(/force other than zero/) });
    expect(no({ drafts: { ...base.drafts, "face-0002": draft({ role: "loaded", mode: "pressure" }) } })).toMatchObject({ ok: false, error: expect.stringMatching(/pressure other than zero/) });
    expect(no({ drafts: { ...base.drafts, "face-0002": draft({ role: "loaded", force: [Number.NaN, 0, 0] }) } })).toMatchObject({ ok: false });
    expect(no({ safetyFactor: 0.5 })).toMatchObject({ ok: false, error: expect.stringMatching(/between 1 and 20/) });
    expect(no({ material: { ...material, poisson_ratio: 0.5 } })).toMatchObject({ ok: false, error: expect.stringMatching(/Poisson/) });
    expect(no({ material: { ...material, allowable_von_mises_mpa: 0 } })).toMatchObject({ ok: false, error: expect.stringMatching(/allowable/) });
  });
});

describe("saved brief", () => {
  const faces = facesFromPreview(preview);
  const brief: DesignBriefDoc = {
    schema: "formamech.design-brief-3d-v1",
    geometry_id: "g",
    faces: [
      { face_tag: "face-0001", role: "clamped", force_n: null, pressure_mpa: null },
      { face_tag: "face-0002", role: "loaded", force_n: null, pressure_mpa: 3 },
    ],
    material: steel,
    safety_factor_target: 2,
    brief_sha256: "ab",
  };

  it("fills the drafts from the saved faces", () => {
    const d = draftsFromBrief(faces, brief);
    expect(d["face-0001"]?.role).toBe("clamped");
    expect(d["face-0002"]).toMatchObject({ role: "loaded", mode: "pressure", pressure: 3 });
    expect(draftsFromBrief(faces, null)["face-0001"]?.role).toBe("free");
    const pinned = draftsFromBrief(faces, {
      ...brief,
      faces: [{ face_tag: "face-0001", role: "supported", force_n: null, pressure_mpa: null, fixed: ["y", "z"] }, ...brief.faces.slice(1)],
    });
    expect(pinned["face-0001"]).toMatchObject({ role: "supported", fixed: ["y", "z"] });
  });

  it("recognises a preset and falls back to custom numbers", () => {
    const presets = { "steel-s355": steel };
    expect(presetIdOf(steel, presets)).toBe("steel-s355");
    expect(presetIdOf({ ...steel, allowable_von_mises_mpa: 300 }, presets)).toBe("custom");
  });

  it("reads the presets from the capability schema", () => {
    const schema = { properties: { material: { properties: { preset: { "x-presets": { "steel-s355": steel } } } } } };
    expect(presetsFromSchema(schema)).toEqual({ "steel-s355": steel });
    expect(presetsFromSchema(undefined)).toEqual({});
    expect(presetsFromSchema({ properties: {} })).toEqual({});
  });
});

describe("loadArrows", () => {
  const faces = facesFromPreview(preview);
  it("points a force the way it pushes and a pressure into the face", () => {
    const force = loadArrows(faces, { "face-0001": draft({ role: "loaded", force: [0, 0, -500] }) });
    expect(force).toHaveLength(1);
    expect(force[0]?.dir).toEqual([0, 0, -1]);
    expect(force[0]?.weight).toBe(1);
    // Face 1 looks along -x, so a positive pressure pushes along +x.
    const pressure = loadArrows(faces, { "face-0001": draft({ role: "loaded", mode: "pressure", pressure: 2 }) });
    expect(pressure[0]?.dir[0]).toBeCloseTo(1);
  });

  it("draws nothing for faces that are not loaded or have no known position", () => {
    expect(loadArrows(faces, { "face-0001": draft({ role: "clamped" }) })).toEqual([]);
    expect(loadArrows(faces, { "face-0002": draft({ role: "loaded", force: [1, 0, 0] }) })).toEqual([]);
  });
});

describe("a pin or bolt in a hole", () => {
  it("is offered on round faces, sent with the force and read back from the brief", () => {
    const mesh = {
      ...preview,
      face_groups: [{ face_tag: "face-0007", area_mm2: 197, triangle_indices: [], kind: "cylindrical", label: "pin bore" }],
    } as unknown as typeof preview;
    expect(facesFromPreview(mesh)[0]?.round).toBe(true);

    const drafts = {
      "face-0001": draft({ role: "clamped" }),
      "face-0007": draft({ role: "loaded", force: [100, 0, 0], pin: true }),
    };
    const built = briefArguments({ workspace: "w", drafts, material: materialFromPreset("steel-s355", steel), safetyFactor: 1.5 });
    if (!built.ok) throw new Error(built.error);
    expect(built.args.faces).toContainEqual({ face_tag: "face-0007", role: "loaded", force_n: [100, 0, 0], pin: true });

    const saved = { faces: [{ face_tag: "face-0007", role: "loaded", force_n: [100, 0, 0], pressure_mpa: null, pin: true }] };
    expect(draftsFromBrief(facesFromPreview(mesh), saved as unknown as DesignBriefDoc)["face-0007"]?.pin).toBe(true);
  });
});
