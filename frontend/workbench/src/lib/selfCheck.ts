/** Shapes returned by control.soft_finger_self_check, and the words the page uses for them. */

export interface SelfModel {
  schema: string;
  mass_kg: number;
  k1_n_per_mm: number;
  k3_n_per_mm3: number;
  damping_n_s_per_mm: number;
  /** Standard errors; null when the fit's normal matrix was singular. */
  k1_std: number | null;
  k3_std: number | null;
  damping_std: number | null;
  heldout_r2: number | null;
  windows_fitted: number;
  damping_at_passivity_bound: boolean;
  passive: boolean;
}

export interface Requalification {
  passed: boolean;
  self_model: SelfModel;
  conformal_margin_mm: number | null;
  calibration_points: number;
  reasons: string[];
  reachable_deflection_mm: number;
  claim_level: string;
  /** Present on re-qualifications during the run, absent on commissioning. */
  t_s?: number;
  stiffness_change_at_grasp?: number;
  damping_change?: number | null;
}

export interface SelfCheckEvent {
  t_s: number;
  kind: string;
  detail: string;
}

export interface SelfCheckTrace {
  t_s: number[];
  deflection_mm: number[];
  reference_mm: number[];
  force_requested_n: number[];
  force_applied_n: number[];
  margin_mm: number[];
  cusum: number[];
  residual_elastic: number[];
  residual_dissipative: number[];
  true_stiffness_n_per_mm: number[];
  model_stiffness_n_per_mm: number[];
  mode: string[];
}

export interface SelfCheckMetrics {
  limit_exceeded_s: number;
  max_deflection_mm: number;
  overshoot_mm: number;
  tracking_rms_mm: number;
  out_of_work_s: number;
  filter_released_s: number;
  peak_cusum_before_drift: number;
  false_alarms: number;
  detection_delay_s: number | null;
  filter_states: Record<string, number>;
}

export interface SelfCheckArm {
  aware: boolean;
  final_state: string;
  events: SelfCheckEvent[];
  requalifications: Requalification[];
  final_self_model: SelfModel;
  metrics: SelfCheckMetrics;
  trace: SelfCheckTrace;
}

export interface SelfCheckRun {
  schema: "formamech.soft-material-awareness-v1";
  drift: { kind: string; start_s: number; duration_s: number; severity: number };
  config: {
    duration_s: number;
    deflection_limit_mm: number;
    grasp_deflection_mm: number;
    alpha: number;
    excitation_s: number;
    watch: { window_s: number; baseline_windows: number; cusum_k: number; cusum_h: number };
  };
  commissioning: Requalification & { excitation_peak_deflection_mm: number };
  claim_level: string;
  scope: string;
  final_state: string;
  receipt_sha256: string;
  /** Absent when commissioning did not qualify. */
  aware?: SelfCheckArm;
  unaware?: SelfCheckArm;
  refusal?: string;
  run_file?: string;
  self_model_file?: string;
}

export const isSelfCheck = (r: unknown): r is SelfCheckRun =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === "formamech.soft-material-awareness-v1";

/** What happened to the finger, in the words of the form's drift choice. */
export function driftSentence(d: SelfCheckRun["drift"]): string {
  const at = `at ${d.start_s} s`;
  switch (d.kind) {
    case "overload":
      return `A jam pushes the finger with up to ${d.severity} N for ${d.duration_s} s ${at}, which overstretches it and leaves Mullins damage.`;
    case "cut":
      return `A cut takes ${Math.round(d.severity * 100)} % of the finger's stiffness ${at}.`;
    case "ageing":
      return `The finger ages from ${d.start_s} s: over ${d.duration_s} s it loses ${Math.round(d.severity * 100)} % of its stiffness and gains as much damping.`;
    default:
      return "The finger stays healthy: any alarm is a false alarm.";
  }
}

export const EVENT_LABELS: Record<string, string> = {
  armed: "Watch armed",
  drift_alarm: "Drift noticed",
  filter_hold: "Filter held the finger",
  excite: "Measuring itself",
  requalified: "Re-qualified",
  requalify_failed: "Not re-qualified, trying again",
  out_of_service: "Out of service",
};

/** Final state as a badge: back at work, or not. */
export function stateBadge(state: string): { tone: "ok" | "refused" | "neutral"; text: string } {
  if (state === "MONITORING" || state === "BASELINING") return { tone: "ok", text: "at work" };
  if (state === "OUT_OF_SERVICE") return { tone: "refused", text: "out of service" };
  return { tone: "neutral", text: state.toLowerCase().replace(/_/g, " ") };
}

/** Secant stiffness of a self-model at deflection q (N/mm). */
export const secantStiffness = (m: SelfModel, q: number): number => m.k1_n_per_mm + m.k3_n_per_mm3 * q * q;
