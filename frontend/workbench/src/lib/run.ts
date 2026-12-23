import type { CapabilitySummary } from "../api/types";

/**
 * Long or unpredictable work runs as a background job so the page never hangs:
 * every FEM or training capability, and CAD generation (the first call loads
 * the OpenCASCADE kernel and can take a minute), and the Newton co-simulation, which
 * takes about a minute on a CPU although it solves no FEM system, and the robot MPC, whose
 * safety filter rolls the robot's dynamics forward for every candidate torque, and the C99 edge
 * export, which serves a few hundred surrogate predictions and compiles and times the C, and the
 * humanoid controller export, which runs the tested walk again and once more with the C code, and the
 * joint-drive simulation and fit, which step the robot's drives through a whole logged run, and
 * the motor warm-up simulation and fit, whose logs last an hour.
 */
const SLOW_BUT_ZERO_SOLVE = new Set([
  "robotics.rollout_newton",
  "control.robot_mpc_track",
  "control.humanoid_stand",
  "control.humanoid_walk",
  "export.c99_edge_runtime",
  "export.humanoid_controller_c99",
  "robotics.simulate_joint_log",
  "robotics.identify_joint_drives",
  "robotics.simulate_motor_temperature_log",
  "robotics.identify_motor_thermal",
]);

export function runsAsJob(cap: Pick<CapabilitySummary, "name" | "cost_class">): boolean {
  return (
    cap.cost_class === "SOLVER_ORACLE" ||
    cap.cost_class === "TRAINING_JOB" ||
    cap.name.startsWith("cad.") ||
    SLOW_BUT_ZERO_SOLVE.has(cap.name)
  );
}

/** "nodal_von_mises_mpa" -> "Nodal von mises mpa" */
export function humanize(key: string): string {
  const s = key.replace(/_/g, " ").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function formatNumber(n: number): string {
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e5 || a < 1e-3) return n.toExponential(2);
  return Number(n.toPrecision(4)).toString();
}

export function formatSeconds(s: number): string {
  if (s < 1) return `${(s * 1000).toFixed(0)} ms`;
  if (s < 120) return `${s.toFixed(1)} s`;
  if (s < 7200) return `${(s / 60).toFixed(1)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}
