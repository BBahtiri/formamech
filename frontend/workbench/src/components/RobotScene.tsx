import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import { Button, Spinner, Tabs } from "../kit";
import { formatNumber } from "../lib/run";
import { type RobotDrawing, type RobotImport, isRobotVisual, visualFileFor } from "../lib/robotics";
import { jointForLink, useRobotSelection } from "../lib/robotSelection";
import type { LinkRole } from "./RobotViewer3D";
import { RobotFigure } from "./RobotResults";

const RobotViewer3D = lazy(() => import("./RobotViewer3D"));

const VIEWS = [
  { id: "3d", label: "3D view" },
  { id: "planes", label: "Side and top views" },
] as const;
type ViewId = (typeof VIEWS)[number]["id"];

/** The robot's 3D view file, cached per saved model so a newly mounted part shows up. */
function useRobotVisual(robotFile: string | null | undefined, modelSha: string | undefined) {
  const path = robotFile ? visualFileFor(robotFile) : null;
  return useQuery({
    queryKey: ["artifact", path, modelSha ?? ""],
    queryFn: () => api.artifactJson<unknown>(path ?? ""),
    enabled: path !== null,
    staleTime: Infinity,
    retry: false,
  });
}

export interface RobotSceneProps {
  drawing: RobotDrawing;
  robotFile?: string | null | undefined;
  /** Hash of the saved robot, so the view file is fetched again after the robot changes. */
  modelSha?: string | undefined;
  roles?: Record<string, LinkRole>;
  markers?: number[][];
  sphere?: { center_mm: number[]; radius_mm: number } | null;
  onPick?: (link: string | null) => void;
  label: string;
}

/** The robot in 3D with its meshes, or as the side and top stick figures; the user switches between them. */
export function RobotScene({ drawing, robotFile, modelSha, roles, markers, sphere = null, onPick, label }: RobotSceneProps) {
  const can3d = drawing.link_rotations !== undefined;
  const [view, setView] = useState<ViewId>(can3d ? "3d" : "planes");
  const visual = useRobotVisual(can3d ? robotFile : null, modelSha);
  const shapes = isRobotVisual(visual.data) ? visual.data : null;
  const missing = shapes ? [...shapes.missing_meshes, ...shapes.unreadable_meshes] : [];
  if (!can3d) return <RobotFigure layers={[{ drawing, style: "pose" }]} sphere={sphere} label={label} />;
  return (
    <Tabs label="Robot view" tabs={VIEWS} value={view} onChange={setView}>
      {view === "3d" ? (
        <div className="stack">
          {visual.isLoading ? (
            <Spinner label="Loading the robot's shapes" />
          ) : (
            <Suspense fallback={<Spinner />}>
              <RobotViewer3D
                drawing={drawing}
                visual={shapes}
                {...(roles ? { roles } : {})}
                {...(markers ? { markers } : {})}
                sphere={sphere}
                {...(onPick ? { onPick } : {})}
                label={`${label} in 3D${onPick ? ". Click a link to pick it, or use the list below." : ""}`}
              />
            </Suspense>
          )}
          {!visual.isLoading && !shapes ? (
            <p className="muted">
              No shapes are saved for this robot, so only its joint segments are drawn. Import it again to save its
              meshes for this view.
            </p>
          ) : null}
          {shapes ? (
            <p className="muted">
              {shapes.source_triangles > shapes.triangles
                ? `Meshes thinned from ${shapes.source_triangles.toLocaleString("en-US")} to ${shapes.triangles.toLocaleString("en-US")} triangles for the view; clearance checks use the collision capsules. `
                : ""}
              {missing.length ? `Not drawn (mesh not found or unreadable): ${missing.slice(0, 4).join("; ")}${missing.length > 4 ? "…" : ""}` : ""}
            </p>
          ) : null}
        </div>
      ) : (
        <RobotFigure layers={[{ drawing, style: "pose" }]} sphere={sphere} label={label} />
      )}
    </Tabs>
  );
}

/**
 * The imported robot with a link picker: pick a link in 3D or in the list, then use it as a grip contact
 * or hold the joint that moves it. The picks fill the pose, reach, MPC and grip forms on this page.
 */
export function RobotLinkPicker({ result }: { result: RobotImport }) {
  const sel = useRobotSelection();
  const setRobot = sel?.setRobot;
  const joints = result.summary.joints;
  const segments = result.home_drawing.segments;
  useEffect(() => {
    setRobot?.(result.robot_file, joints, segments);
  }, [setRobot, result.robot_file, joints, segments]);
  const [picked, setPicked] = useState<string | null>(null);
  const links = useMemo(() => Object.keys(result.home_drawing.links), [result.home_drawing.links]);
  const moving = useMemo(() => new Set(joints.map((j) => j.name)), [joints]);
  const roles = useMemo(() => {
    const out: Record<string, LinkRole> = {};
    if (!sel || sel.robotFile !== result.robot_file) return out;
    for (const link of links) {
      const j = jointForLink(link, segments, moving);
      if (j && sel.locked[j] !== undefined) out[link] = "locked";
    }
    for (const c of sel.contacts) out[c.link] = "contact";
    if (picked) out[picked] = "selected";
    return out;
  }, [sel, result.robot_file, links, segments, moving, picked]);

  const scene = (
    <RobotScene
      drawing={result.home_drawing}
      robotFile={result.robot_file}
      modelSha={result.model_sha256}
      roles={roles}
      {...(sel ? { onPick: setPicked } : {})}
      label="the robot at its home pose"
    />
  );
  if (!sel) return scene;
  const joint = picked ? jointForLink(picked, segments, moving) : null;
  const jointInfo = joint ? joints.find((j) => j.name === joint) : undefined;
  const held = joint ? sel.locked[joint] !== undefined : false;
  return (
    <div className="stack">
      {scene}
      <div className="row">
        <label className="row" style={{ gap: 8 }}>
          <span>Link</span>
          <select value={picked ?? ""} onChange={(e) => setPicked(e.target.value || null)} aria-label="Pick a link">
            <option value="">none</option>
            {links.map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
        </label>
        {picked ? (
          <>
            <span className="muted">
              {jointInfo
                ? `moved by ${jointInfo.name}${jointInfo.lower !== null && jointInfo.upper !== null ? ` (${formatNumber(jointInfo.lower)} to ${formatNumber(jointInfo.upper)} ${jointInfo.unit})` : ""}`
                : "fixed to the base"}
            </span>
            <Button variant="secondary" onClick={() => sel.addContact(picked)}>
              Use as a grip contact
            </Button>
            {joint ? (
              <Button variant="secondary" onClick={() => (held ? sel.unlockJoint(joint) : sel.lockJoint(joint))}>
                {held ? `Let ${joint} move` : `Hold ${joint}`}
              </Button>
            ) : null}
          </>
        ) : (
          <span className="muted">Pick a hand or fingertip for the grip check, or a joint to hold still.</span>
        )}
      </div>
      {sel.contacts.length || Object.keys(sel.locked).length ? (
        <div className="stack" aria-live="polite">
          {sel.contacts.length ? (
            <div className="row">
              <span className="eyebrow">Grip contacts</span>
              {sel.contacts.map((c, k) => (
                <Button key={`${c.link}-${k}`} variant="tertiary" onClick={() => sel.removeContact(k)} aria-label={`Remove grip contact ${c.link}`}>
                  <span className="mono">{c.link}</span> ×
                </Button>
              ))}
            </div>
          ) : null}
          {Object.keys(sel.locked).length ? (
            <div className="row">
              <span className="eyebrow">Held joints</span>
              {Object.entries(sel.locked).map(([name, value]) => (
                <Button key={name} variant="tertiary" onClick={() => sel.unlockJoint(name)} aria-label={`Stop holding ${name}`}>
                  <span className="mono">
                    {name} at {formatNumber(value)} {sel.joints.find((j) => j.name === name)?.unit ?? ""}
                  </span>{" "}
                  ×
                </Button>
              ))}
            </div>
          ) : null}
          <div className="row">
            <span className="muted">
              These fill the pose check, reach, MPC and grip check below; joint positions there are then given for the
              joints that still move.
            </span>
            <Button variant="tertiary" onClick={sel.clear}>
              Clear the picks
            </Button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
