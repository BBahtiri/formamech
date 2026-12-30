import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { PreviewMesh, Project } from "../api/types";
import { readBrief } from "../lib/brief";
import { Button, Card, EmptyState, Spinner, StatusBadge } from "../kit";
import {
  briefArguments,
  describeFace,
  draftsFromBrief,
  emptyDraft,
  facesFromPreview,
  inWorkspace,
  loadArrows,
  materialFromPreset,
  presetIdOf,
  presetsFromSchema,
  ROLE_LABEL,
  workspaceOfPreview,
  type FaceDraft,
  type MaterialDraft,
  type Role,
} from "../lib/faceRoles";
import { cyclesFromBrief, presetsWithCurve, type CyclesDraft } from "../lib/loadCycles";
import { refreshProjectViews, useCapability } from "../lib/queries";
import { LoadCyclesFields } from "./LoadCyclesFields";
import { RequirementsEditor } from "./RequirementsEditor";
import { StatementProposal } from "./StatementProposal";

const FacePicker = lazy(() => import("./FacePicker"));

const CUSTOM: MaterialDraft = {
  preset: "custom",
  name: "custom material",
  youngs_modulus_mpa: 70000,
  poisson_ratio: 0.3,
  allowable_von_mises_mpa: 200,
  density_g_per_cm3: 7.85,
};

const num = (v: string): number => (v.trim() === "" ? Number.NaN : Number(v));

function VectorInput({ value, onChange }: { value: [number, number, number]; onChange: (v: [number, number, number]) => void }) {
  return (
    <span className="row" style={{ gap: 4 }}>
      {(["x", "y", "z"] as const).map((axis, k) => (
        <input
          key={axis}
          type="number"
          aria-label={`Force ${axis} (N)`}
          title={`Force along ${axis} in N`}
          step="any"
          value={Number.isFinite(value[k]) ? value[k] : ""}
          onChange={(e) => {
            const next: [number, number, number] = [...value];
            next[k] = num(e.target.value);
            onChange(next);
          }}
          style={{ width: 84 }}
        />
      ))}
      <span className="muted">N</span>
    </span>
  );
}

/**
 * States the engineering problem on the user's own part: which faces are held, which are loaded and by how
 * much, what the part is made of and the safety factor it must reach. Pick a face in the picture or in the table.
 */
export function BriefEditor({ project }: { project: Project }) {
  const qc = useQueryClient();
  const previews = useMemo(() => [...project.previews].sort((a, b) => b.mtime - a.mtime), [project.previews]);
  const [previewPath, setPreviewPath] = useState("");
  useEffect(() => {
    if (!previews.some((p) => p.path === previewPath)) setPreviewPath(previews[0]?.path ?? "");
  }, [previews, previewPath]);
  const workspace = previewPath ? workspaceOfPreview(previewPath) : "";

  const preview = useQuery({
    queryKey: ["preview-mesh", previewPath],
    queryFn: () => api.artifactJson<PreviewMesh>(previewPath),
    enabled: previewPath !== "",
  });
  // The project scan says whether this workspace has a brief, so a missing one is never requested.
  const briefRow = project.briefs?.find((b) => b.workspace === workspace);
  const saved = useQuery({
    queryKey: ["design-brief", workspace, briefRow?.mtime ?? 0],
    queryFn: () => (briefRow ? readBrief(inWorkspace(workspace, "design_brief_3d.json")) : Promise.resolve(null)),
    enabled: workspace !== "",
    retry: false,
  });
  const { data: cap } = useCapability("cad.set_design_brief_3d");
  const presets = useMemo(() => presetsFromSchema(cap?.input_schema), [cap]);
  const withCurve = useMemo(() => presetsWithCurve(cap?.input_schema), [cap]);

  const faces = useMemo(() => (preview.data ? facesFromPreview(preview.data) : []), [preview.data]);
  const savedUsable =
    saved.data && preview.data && saved.data.geometry_id === preview.data.geometry_id ? saved.data : null;
  const stale = Boolean(saved.data && preview.data && saved.data.geometry_id !== preview.data.geometry_id);

  const [drafts, setDrafts] = useState<Record<string, FaceDraft>>({});
  const [material, setMaterial] = useState<MaterialDraft>(CUSTOM);
  const [safety, setSafety] = useState(1.5);
  const [cycles, setCycles] = useState<CyclesDraft | null>(null);
  const [cyclesTouched, setCyclesTouched] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);

  // Start from the saved brief when there is one, otherwise from nothing assigned.
  const loadedKey = `${previewPath}|${preview.data?.geometry_id ?? ""}|${saved.data?.brief_sha256 ?? "none"}|${Object.keys(presets).length}`;
  useEffect(() => {
    if (!preview.data || saved.isLoading) return;
    setDrafts(draftsFromBrief(faces, savedUsable));
    setSelected(null);
    setError(null);
    setCycles(cyclesFromBrief(savedUsable));
    setCyclesTouched(false);
    if (savedUsable) {
      const m = savedUsable.material;
      setMaterial({
        preset: presetIdOf(m, presets),
        name: m.name,
        youngs_modulus_mpa: m.youngs_modulus_mpa,
        poisson_ratio: m.poisson_ratio,
        allowable_von_mises_mpa: m.allowable_von_mises_mpa,
        density_g_per_cm3: m.density_g_per_cm3,
      });
      setSafety(savedUsable.safety_factor_target);
    } else {
      const first = Object.entries(presets).find(([id]) => id === "aluminium-6061-t6") ?? Object.entries(presets)[0];
      if (first) setMaterial(materialFromPreset(first[0], first[1]));
    }
  }, [loadedKey, saved.isLoading]);

  const roles = useMemo(() => {
    const out: Record<string, Role> = {};
    for (const [tag, d] of Object.entries(drafts)) out[tag] = d.role;
    return out;
  }, [drafts]);
  const arrows = useMemo(() => loadArrows(faces, drafts), [faces, drafts]);

  const setDraft = (tag: string, patch: Partial<FaceDraft>) => {
    setDone(null);
    setDrafts((d) => ({ ...d, [tag]: { ...(d[tag] ?? emptyDraft()), ...patch } }));
  };
  /** Another material may bring no S-N curve of its own, or bring one where numbers were typed for the last one. */
  const chooseMaterial = (next: MaterialDraft) => {
    setDone(null);
    setMaterial(next);
    setCyclesTouched(true);
    setCycles((c) => c && { ...c, curve: withCurve.includes(next.preset) ? "typical" : c.curve === "typical" ? "tensile" : c.curve });
  };
  const setRole = (tag: string, role: Role) => {
    const current = drafts[tag] ?? emptyDraft();
    if (role === "supported" && current.fixed.length === 0) {
      // A roller holds the direction the face looks along; start there, the user can change it.
      const n = faces.find((f) => f.face_tag === tag)?.normal_mm ?? null;
      const axis = n ? (["x", "y", "z"] as const)[n.map(Math.abs).indexOf(Math.max(...n.map(Math.abs)))] : undefined;
      setDraft(tag, { role, fixed: axis ? [axis] : [] });
      return;
    }
    setDraft(tag, { role });
  };

  const save = async () => {
    const built = briefArguments({ workspace, drafts, material, safetyFactor: safety, cycles });
    if (!built.ok) {
      setError(built.error);
      setDone(null);
      return;
    }
    setBusy(true);
    setError(null);
    setDone(null);
    try {
      const env = await api.invoke("cad.set_design_brief_3d", built.args, false);
      if (!env.ok) {
        setError([env.error_message, env.recovery_hint].filter(Boolean).join(" "));
        return;
      }
      const r = env.result as { clamped_faces: string[]; loaded_faces: string[] } | null;
      setDone(
        `Saved: ${r?.clamped_faces.length ?? 0} clamped, ${r?.loaded_faces.length ?? 0} loaded, ${material.name}.`,
      );
      refreshProjectViews(qc);
      void qc.invalidateQueries({ queryKey: ["design-brief"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (previews.length === 0) {
    return (
      <EmptyState
        title="No part to describe yet"
        detail="Generate a sample part or import a STEP or STL file below, then state how it is held and loaded."
      />
    );
  }

  const clamped = Object.values(drafts).filter((d) => d.role === "clamped").length;
  const loaded = Object.values(drafts).filter((d) => d.role === "loaded").length;
  const sel = selected ? faces.find((f) => f.face_tag === selected) : undefined;

  return (
    <section className="stack" aria-labelledby="brief-title">
      <div className="row spread">
        <h2 id="brief-title" style={{ margin: 0 }}>
          How is it held and loaded?
        </h2>
        <span className="row">
          {previews.length > 1 ? (
            <select aria-label="Part" style={{ width: "auto" }} value={previewPath} onChange={(e) => setPreviewPath(e.target.value)}>
              {previews.map((p) => (
                <option key={p.path} value={p.path}>
                  {workspaceOfPreview(p.path)}
                </option>
              ))}
            </select>
          ) : null}
          {savedUsable && briefRow?.status !== "drifted" ? <StatusBadge tone="ok">brief saved</StatusBadge> : null}
          {stale ? <StatusBadge tone="fallback">saved for an earlier geometry</StatusBadge> : null}
          {briefRow?.status === "drifted" ? <StatusBadge tone="fallback">changed elsewhere since saved, save again</StatusBadge> : null}
        </span>
      </div>
      <p className="muted">
        Click a face of the part, or use the table, to say which faces are held fixed and which carry a load. The
        same brief drives the stress analysis and the certified check, so you describe the problem once.
      </p>
      {workspace ? <StatementProposal key={workspace} workspace={workspace} /> : null}
      {preview.isLoading || saved.isLoading ? <Spinner /> : null}
      {preview.data ? (
        <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 1fr)", alignItems: "start" }}>
          <div className="stack" style={{ gap: 8 }}>
            <Suspense fallback={<Spinner />}>
              <FacePicker mesh={preview.data} roles={roles} selected={selected} onPick={setSelected} arrows={arrows} />
            </Suspense>
            <div className="row muted" style={{ gap: 12 }} aria-label="Colour key">
              <span><span style={{ color: "rgb(64,140,242)" }}>■</span> clamped</span>
              <span><span style={{ color: "rgb(51,191,166)" }}>■</span> supported</span>
              <span><span style={{ color: "rgb(242,140,51)" }}>■</span> loaded</span>
              <span><span style={{ color: "rgb(140,145,166)" }}>■</span> free</span>
              <span>Yellow arrows show the direction of each load.</span>
            </div>
            {preview.data.notes?.map((note) => (
              <p key={note} className="muted" style={{ margin: 0 }}>
                {note}
              </p>
            ))}
          </div>
          <div className="stack" style={{ gap: 8 }}>
            <div className="row" aria-live="polite">
              <span className="muted">
                {sel ? (
                  <>
                    Selected <strong className="mono">{sel.face_tag}</strong>: {describeFace(sel)}
                  </>
                ) : (
                  "No face selected."
                )}
              </span>
            </div>
            <div className="row">
              {(["clamped", "supported", "loaded", "free"] as const).map((r) => (
                <Button key={r} variant="secondary" disabled={!sel} onClick={() => sel && setRole(sel.face_tag, r)}>
                  {r === "free" ? "Make free" : r === "clamped" ? "Clamp it" : r === "supported" ? "Support it" : "Load it"}
                </Button>
              ))}
            </div>
            <table className="table" aria-label="Faces of the part">
              <thead>
                <tr>
                  <th>Face</th>
                  <th>Role</th>
                </tr>
              </thead>
              <tbody>
                {faces.map((f) => {
                  const d = drafts[f.face_tag] ?? emptyDraft();
                  return (
                    <tr
                      key={f.face_tag}
                      aria-selected={selected === f.face_tag}
                      onClick={() => setSelected(f.face_tag)}
                      style={selected === f.face_tag ? { background: "var(--surface-1)" } : undefined}
                    >
                      <td>
                        <span className="mono">{f.face_tag}</span>
                        <br />
                        <span className="muted">{describeFace(f)}</span>
                      </td>
                      <td>
                        <div className="stack" style={{ gap: 6 }}>
                          <select
                            aria-label={`Role of ${f.face_tag}`}
                            value={d.role}
                            onChange={(e) => setRole(f.face_tag, e.target.value as Role)}
                          >
                            {(["free", "clamped", "supported", "loaded"] as const).map((r) => (
                              <option key={r} value={r}>
                                {ROLE_LABEL[r]}
                              </option>
                            ))}
                          </select>
                          {d.role === "supported" ? (
                            <fieldset className="row" style={{ gap: 8, border: 0, padding: 0, margin: 0 }}>
                              <legend className="muted" style={{ padding: 0 }}>
                                Holds
                              </legend>
                              {(["x", "y", "z"] as const).map((a) => (
                                <label key={a} className="row" style={{ gap: 4 }}>
                                  <input
                                    type="checkbox"
                                    aria-label={`${f.face_tag} holds ${a}`}
                                    checked={d.fixed.includes(a)}
                                    onChange={(e) =>
                                      setDraft(f.face_tag, {
                                        fixed: e.target.checked ? [...d.fixed, a] : d.fixed.filter((v) => v !== a),
                                      })
                                    }
                                  />
                                  {a}
                                </label>
                              ))}
                            </fieldset>
                          ) : null}
                          {d.role === "loaded" ? (
                            <div className="stack" style={{ gap: 6 }}>
                              <select
                                aria-label={`Load type of ${f.face_tag}`}
                                value={d.mode === "force" && d.pin ? "pin" : d.mode}
                                onChange={(e) =>
                                  setDraft(
                                    f.face_tag,
                                    e.target.value === "pressure" ? { mode: "pressure", pin: false } : { mode: "force", pin: e.target.value === "pin" },
                                  )
                                }
                              >
                                <option value="force">Force, spread over the face</option>
                                {f.round || d.pin ? <option value="pin">Force from a pin or bolt in the hole</option> : null}
                                <option value="pressure">Pressure, into the face</option>
                              </select>
                              {d.mode === "force" && d.pin ? (
                                <span className="muted">
                                  It presses on the side it is pushed against. Choose this on every face of the hole, each
                                  with its share of the force.
                                </span>
                              ) : null}
                              {d.mode === "force" ? (
                                <VectorInput value={d.force} onChange={(force) => setDraft(f.face_tag, { force })} />
                              ) : (
                                <span className="row" style={{ gap: 4 }}>
                                  <input
                                    type="number"
                                    aria-label={`Pressure on ${f.face_tag} (MPa)`}
                                    step="any"
                                    value={Number.isFinite(d.pressure) ? d.pressure : ""}
                                    onChange={(e) => setDraft(f.face_tag, { pressure: num(e.target.value) })}
                                    style={{ width: 110 }}
                                  />
                                  <span className="muted">MPa</span>
                                </span>
                              )}
                            </div>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      <Card>
        <div className="stack">
          <h3 style={{ margin: 0 }}>Material and target</h3>
          <div className="grid grid-3">
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Material</span>
              <select
                aria-label="Material"
                value={material.preset}
                onChange={(e) => {
                  const p = presets[e.target.value];
                  chooseMaterial(p ? materialFromPreset(e.target.value, p) : { ...material, preset: "custom" });
                }}
              >
                {Object.entries(presets).map(([id, p]) => (
                  <option key={id} value={id}>
                    {p.name}
                  </option>
                ))}
                <option value="custom">Other, enter numbers</option>
              </select>
            </label>
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Young&apos;s modulus (MPa)</span>
              <input
                type="number"
                aria-label="Young's modulus (MPa)"
                min={1}
                value={Number.isFinite(material.youngs_modulus_mpa) ? material.youngs_modulus_mpa : ""}
                onChange={(e) => chooseMaterial({ ...material, preset: "custom", youngs_modulus_mpa: num(e.target.value) })}
              />
            </label>
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Poisson&apos;s ratio</span>
              <input
                type="number"
                aria-label="Poisson's ratio"
                min={0}
                max={0.49}
                step={0.01}
                value={Number.isFinite(material.poisson_ratio) ? material.poisson_ratio : ""}
                onChange={(e) => chooseMaterial({ ...material, preset: "custom", poisson_ratio: num(e.target.value) })}
              />
            </label>
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Allowable von Mises stress (MPa)</span>
              <input
                type="number"
                aria-label="Allowable von Mises stress (MPa)"
                min={0}
                value={Number.isFinite(material.allowable_von_mises_mpa) ? material.allowable_von_mises_mpa : ""}
                onChange={(e) => setMaterial((m) => ({ ...m, allowable_von_mises_mpa: num(e.target.value) }))}
              />
            </label>
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted">Safety factor to reach</span>
              <input
                type="number"
                aria-label="Safety factor to reach"
                min={1}
                max={20}
                step={0.1}
                value={Number.isFinite(safety) ? safety : ""}
                onChange={(e) => {
                  setDone(null);
                  setSafety(num(e.target.value));
                }}
              />
            </label>
          </div>
          <LoadCyclesFields
            value={cycles}
            onChange={(next) => {
              setDone(null);
              setCyclesTouched(true);
              setCycles(next);
            }}
            typical={withCurve.includes(material.preset)}
            saved={cyclesTouched ? undefined : savedUsable?.load_cycles}
          />
          <span className="muted">
            Preset values are typical handbook numbers, not a material certificate. The allowable stress is your
            decision; the preset only suggests yield. This is the project&apos;s material: Analysis, the utilisation
            check and the Material page all read it from here.
          </span>
        </div>
      </Card>

      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
      {done ? (
        <div className="banner" role="status">
          <span>{done}</span>
          <Link to="/p/certify">Check the part against it</Link>
          <Link to="/p/analysis?physics=fem.solve_3d_solid">Run a stress analysis</Link>
        </div>
      ) : null}
      <div className="row">
        <Button variant="primary" disabled={busy || !preview.data} onClick={() => void save()}>
          Save brief
        </Button>
        <span className="muted">
          {clamped} clamped, {loaded} loaded. Saving sets the supports and loads of this part for every analysis.
        </span>
        {busy ? <Spinner label="Saving" /> : null}
      </div>
      {workspace ? (
        <RequirementsEditor
          key={workspace}
          project={project}
          workspace={workspace}
          briefSaved={Boolean(savedUsable) && briefRow?.status === "present"}
        />
      ) : null}
    </section>
  );
}
