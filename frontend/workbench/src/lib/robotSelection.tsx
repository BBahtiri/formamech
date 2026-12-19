import { type ReactNode, createContext, useCallback, useContext, useMemo, useState } from "react";
import type { RobotDrawing, RobotJointSummary } from "./robotics";

/** A grip contact picked on the robot: a link and a point in its frame (mm). */
export interface PickedContact {
  link: string;
  point_mm: number[];
}

/** A change a page asks a capability form to take on; applied when `version` changes. */
export interface FormPatch {
  version: number;
  apply: (form: Record<string, unknown>) => Record<string, unknown>;
}

interface Selection {
  robotFile: string | null;
  joints: RobotJointSummary[];
  segments: RobotDrawing["segments"];
  contacts: PickedContact[];
  /** Held joints by name, in display units (deg, mm for sliders). */
  locked: Record<string, number>;
  version: number;
}

export interface RobotSelectionApi extends Selection {
  setRobot: (robotFile: string, joints: RobotJointSummary[], segments: RobotDrawing["segments"]) => void;
  addContact: (link: string) => void;
  removeContact: (index: number) => void;
  lockJoint: (joint: string) => void;
  unlockJoint: (joint: string) => void;
  clear: () => void;
  /** The patch every robot form on the page takes: held joints, and for the grip check the contacts. */
  patchFor: (withContacts: boolean) => FormPatch | undefined;
}

const EMPTY: Selection = { robotFile: null, joints: [], segments: [], contacts: [], locked: {}, version: 0 };
const Context = createContext<RobotSelectionApi | null>(null);

/** The moving joint that moves ``link``: its own joint, or the nearest moving one above a fixed mount. */
export function jointForLink(link: string, segments: RobotDrawing["segments"], moving: Set<string>): string | null {
  let current = link;
  for (let guard = 0; guard < 256; guard++) {
    const seg = segments.find((s) => s.to === current);
    if (!seg) return null;
    if (moving.has(seg.joint)) return seg.joint;
    current = seg.from;
  }
  return null;
}

/** Where a held joint stays: zero, or the nearest end of its range when zero is outside it. */
export function holdValue(j: RobotJointSummary): number {
  const lo = j.lower ?? -Infinity;
  const hi = j.upper ?? Infinity;
  return Math.min(Math.max(0, lo), hi);
}

const POSITION_KEYS = ["joint_positions", "start_joint_positions", "target_joint_positions"] as const;

/**
 * Bring a form in line with the held joints: set `locked_joints`, and re-order any joint-position list
 * that was written for the joints the form held before (a value per moving joint), so that a held
 * joint's entry is dropped and a freed joint gets its hold value back. An optional pose written for a
 * different robot is dropped, so the check runs at home.
 */
export function applyLocks(
  form: Record<string, unknown>,
  joints: RobotJointSummary[],
  locked: Record<string, number>,
): Record<string, unknown> {
  const before = new Set(Object.keys((form.locked_joints as Record<string, number> | undefined) ?? {}));
  const after = new Set(Object.keys(locked));
  const movingBefore = joints.filter((j) => !before.has(j.name));
  const movingAfter = joints.filter((j) => !after.has(j.name));
  const next: Record<string, unknown> = { ...form };
  for (const key of POSITION_KEYS) {
    const values = form[key];
    if (!Array.isArray(values)) continue;
    if (values.length !== movingBefore.length) {
      // Written for another robot (such as the demo arm's example): the optional pose falls back
      // to the robot's home; a start or target the user must give is left for them to see.
      if (key === "joint_positions" && values.length !== movingAfter.length) delete next[key];
      continue;
    }
    const byName = new Map(movingBefore.map((j, k) => [j.name, values[k] as unknown]));
    next[key] = movingAfter.map((j) => (byName.has(j.name) ? byName.get(j.name) : holdValue(j)));
  }
  if (after.size) next.locked_joints = { ...locked };
  else delete next.locked_joints;
  if (after.size) delete next.free_joints;
  return next;
}

export function RobotSelectionProvider({ children }: { children: ReactNode }) {
  const [sel, setSel] = useState<Selection>(EMPTY);
  const bump = (s: Selection): Selection => ({ ...s, version: s.version + 1 });

  const setRobot = useCallback((robotFile: string, joints: RobotJointSummary[], segments: RobotDrawing["segments"]) => {
    setSel((s) =>
      s.robotFile === robotFile ? { ...s, joints, segments } : { ...EMPTY, robotFile, joints, segments, version: s.version },
    );
  }, []);
  const addContact = useCallback((link: string) => {
    setSel((s) => bump({ ...s, contacts: [...s.contacts, { link, point_mm: [0, 0, 0] }] }));
  }, []);
  const removeContact = useCallback((index: number) => {
    setSel((s) => bump({ ...s, contacts: s.contacts.filter((_, k) => k !== index) }));
  }, []);
  const lockJoint = useCallback((joint: string) => {
    setSel((s) => {
      const j = s.joints.find((x) => x.name === joint);
      return j ? bump({ ...s, locked: { ...s.locked, [joint]: holdValue(j) } }) : s;
    });
  }, []);
  const unlockJoint = useCallback((joint: string) => {
    setSel((s) => {
      const { [joint]: _gone, ...rest } = s.locked;
      return bump({ ...s, locked: rest });
    });
  }, []);
  const clear = useCallback(() => setSel((s) => bump({ ...s, contacts: [], locked: {} })), []);

  const patchFor = useCallback(
    (withContacts: boolean): FormPatch | undefined => {
      if (sel.version === 0 || !sel.joints.length) return undefined;
      return {
        version: sel.version,
        apply: (form) => {
          const next = applyLocks(form, sel.joints, sel.locked);
          if (withContacts && sel.contacts.length) next.contacts = sel.contacts.map((c) => ({ ...c, point_mm: [...c.point_mm] }));
          return next;
        },
      };
    },
    [sel],
  );

  const api = useMemo<RobotSelectionApi>(
    () => ({ ...sel, setRobot, addContact, removeContact, lockJoint, unlockJoint, clear, patchFor }),
    [sel, setRobot, addContact, removeContact, lockJoint, unlockJoint, clear, patchFor],
  );
  return <Context.Provider value={api}>{children}</Context.Provider>;
}

/** The picks of the robot on this page, or null outside the Your robot section. */
export function useRobotSelection(): RobotSelectionApi | null {
  return useContext(Context);
}
