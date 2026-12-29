import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { ApiError, api } from "../api/client";
import type { ImportedBrief, Job } from "../api/types";
import { BushingLink } from "../components/BushingLink";
import { BriefEditor } from "../components/BriefEditor";
import { JobCard } from "../components/JobCard";
import { KeptBrief } from "../components/KeptBrief";
import { MeshPanel } from "../components/MeshPanel";
import { Link } from "react-router-dom";
import { Button, Card, EmptyState, EpistemicBanner, Spinner } from "../kit";
import { useActiveJob, useDoctor, useProject } from "../lib/queries";
import { newPartFolder, partFolders } from "../lib/runTarget";
import { AdvancedCapabilities } from "./PageView";

const MESHING = ["cad.generate_sample_3d", "cad.import_3d", "cad.generate_sample_2d"] as const;
/** Preflight checks the sample parts and STEP import depend on. */
const MESHING_NEEDS = ["gmsh", "safetensors"];
/** Files the import takes. An STL file, or a STEP file without a solid, holds only the skin of the part. */
const CAD_FILES = ".step,.stp,.stl";
const STL_UNITS = ["mm", "cm", "m"] as const;

const TEMPLATES = [
  { id: "box", title: "Block", detail: "A plain rectangular block. The simplest first analysis." },
  { id: "l-bracket", title: "L bracket", detail: "Classic stress concentration at the inner corner." },
  { id: "mounting-lug", title: "Mounting lug", detail: "A lug with a bolt hole, loaded through the hole." },
] as const;

const FIRST_PART = "study_3d";
/** Not a folder: the new part gets one of its own. */
const OWN_FOLDER = "";

/** Geometry hub: see the part, generate a sample, or bring your own CAD file. */
export function GeometryPage() {
  const project = useProject().data;
  const qc = useQueryClient();
  const [mesh, setMesh] = useState(8);
  const [stlUnit, setStlUnit] = useState<(typeof STL_UNITS)[number]>("mm");
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [clicked, setClicked] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  // Parts of the project live in folders of their own. The first goes where every page looks for it.
  const parts = partFolders(project);
  const [place, setPlace] = useState<string | null>(null);
  const usual = parts.includes(FIRST_PART) ? FIRST_PART : (parts[0] ?? FIRST_PART);
  const where = place !== null && (place === OWN_FOLDER || parts.includes(place)) ? place : usual;
  const folderFor = (name: string) => ({ workspace_dir: where === OWN_FOLDER ? newPartFolder(name, parts) : where });
  // Meshing runs as a background job; the buttons stay off until it ends so it is not started twice.
  const meshing = useActiveJob(MESHING);
  const off = busy || meshing;
  // Say up front when the mesher cannot run, instead of failing deep inside the first job.
  const doctor = useDoctor().data;
  const blockers = (doctor?.checks ?? []).filter((c) => MESHING_NEEDS.includes(c.id) && !c.ok);

  const start = async (run: () => Promise<Job>) => {
    setBusy(true);
    setError(null);
    try {
      setJobId((await run()).id);
      // Read the job list now, so the buttons stay off from submission until the job ends.
      await qc.invalidateQueries({ queryKey: ["jobs"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };

  const onFile = (f: File | undefined) => {
    if (!f) return;
    void start(async () => {
      const up = await api.upload(f);
      const unit = /\.stl$/i.test(f.name) ? { stl_unit: stlUnit } : {};
      return api.submitJob("cad.import_3d", { step_path: up.path, mesh_size_mm: mesh, ...unit, ...folderFor(f.name) }, false);
    });
  };

  return (
    <>
      <div className="page-head">
        <span className="eyebrow">Build</span>
        <h1>Geometry</h1>
        <p className="muted">
          Start from a sample part or your own STEP or STL file. FormaMech meshes it and keeps the named faces so
          loads and supports can refer to them in the next step.
        </p>
      </div>

      {project && project.previews.length === 0 ? <MeshPanel project={project} /> : null}
      {project && project.previews.length > 0 ? <BriefEditor project={project} /> : null}

      <section className="stack">
        <h2>Add a part</h2>
        <BushingLink detail="Building a rubber-metal bushing? The parametric bushing family meshes the rubber between its sleeves, with the sleeves tagged." />
        <label className="row muted" style={{ gap: 8 }}>
          Mesh size (mm)
          <input
            type="number"
            aria-label="Mesh size (mm)"
            min={1}
            max={50}
            step={0.5}
            value={mesh}
            onChange={(e) => setMesh(Number(e.target.value))}
            style={{ width: 90 }}
          />
          <span>Smaller is more accurate and slower. The first run loads the CAD kernel and can take a minute.</span>
        </label>
        {parts.length > 0 ? (
          <label className="row muted" style={{ gap: 8 }}>
            Put it
            <select aria-label="Put it" style={{ width: "auto" }} value={where} onChange={(e) => setPlace(e.target.value)}>
              {parts.map((folder) => (
                <option key={folder} value={folder}>
                  {parts.length === 1 ? "In place of your part" : `In place of the part in ${folder}`}
                </option>
              ))}
              <option value={OWN_FOLDER}>Beside it, as a part of its own</option>
            </select>
            <span>Two parts can be pressed together on the Analysis page.</span>
          </label>
        ) : null}
        {blockers.length > 0 ? (
          <div className="banner banner-danger" role="alert">
            <span>
              Meshing cannot run on this machine yet: {blockers.map((b) => b.label).join("; ")}.{" "}
              <Link to="/preflight">See Preflight for how to install it</Link>.
            </span>
          </div>
        ) : null}
        <div className="grid grid-3">
          {TEMPLATES.map((t) => (
            <Card key={t.id}>
              <div className="stack">
                <h3>{t.title}</h3>
                <span className="muted">{t.detail}</span>
                <Button
                  variant="secondary"
                  disabled={off}
                  onClick={() => {
                    setClicked(t.id);
                    void start(() => api.submitJob("cad.generate_sample_3d", { template: t.id, mesh_size_mm: mesh, ...folderFor(t.id) }, false));
                  }}
                >
                  {meshing && clicked === t.id ? (
                    <>
                      <Spinner label="Generating" /> Generating…
                    </>
                  ) : (
                    "Generate"
                  )}
                </Button>
              </div>
            </Card>
          ))}
          <Card>
            <div className="stack">
              <h3>Your CAD file</h3>
              <span className="muted">
                Upload a .step, .stp or .stl file. It stays inside this project folder. A file that holds only the skin of
                the part is filled, and its holes and flat faces are found.
              </span>
              <label className="row muted" style={{ gap: 8 }}>
                Unit of an STL file
                <select
                  aria-label="Unit of an STL file"
                  style={{ width: "auto" }}
                  value={stlUnit}
                  onChange={(e) => setStlUnit(e.target.value as (typeof STL_UNITS)[number])}
                >
                  {STL_UNITS.map((u) => (
                    <option key={u} value={u}>
                      {u}
                    </option>
                  ))}
                </select>
              </label>
              {project?.part_checks?.length ? (
                <Link to="/p/certify#revision">Changed a part you already checked? Check the new version</Link>
              ) : null}
              <input
                ref={file}
                type="file"
                accept={CAD_FILES}
                hidden
                aria-label="CAD file"
                onChange={(e) => onFile(e.target.files?.[0])}
              />
              <Button variant="primary" disabled={off} onClick={() => file.current?.click()}>
                Choose file
              </Button>
            </div>
          </Card>
          <Card>
            <div className="stack">
              <h3>2D bracket</h3>
              <span className="muted">The planar demo part of the 2D plane-stress flow. That flow, with boundary picking, compile and qualify, is in the classic interface: run formamech ui --legacy.</span>
              <Button
                disabled={off}
                onClick={() =>
                  void start(() => api.submitJob("cad.generate_sample_2d", { mesh_size_mm: mesh }, false))
                }
              >
                Generate
              </Button>
            </div>
          </Card>
        </div>
        {error ? (
          <div className="banner banner-danger" role="alert">
            {error}
          </div>
        ) : null}
        {jobId ? (
          <JobCard jobId={jobId} renderResult={(e) => <KeptBrief brief={(e.result as { brief?: ImportedBrief } | null)?.brief} />} />
        ) : null}
      </section>

      <EmptyState
        title="DXF and other 2D formats"
        detail="2D import is not available as a capability yet, so it is not offered here instead of pretending."
      />
      <AdvancedCapabilities pageId="geometry" />
      <EpistemicBanner>
        Meshing and CAD conversion are deterministic operations. They do not validate the physics of the model.
      </EpistemicBanner>
    </>
  );
}
