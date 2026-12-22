/** robotics.contact_log_check: where a logged contact slipped, and where the tool jammed. */

export interface SlipEvent {
  kind: "slip";
  start_s: number;
  end_s: number;
  duration_s: number;
  sideways_force_n: number;
  pressing_force_n: number;
  /** Null when no squeeze the fingertip was measured at carries that much. */
  press_with_n: number | null;
}

export interface StopEvent {
  /** A stall is a loaded tool that stands still without falling behind its command. */
  kind: "jam" | "stall";
  start_s: number;
  end_s: number;
  duration_s: number;
  peak_force_n: number;
  moved_mm: number;
  /** How far the command moved on without the tool; null without a commanded position. */
  behind_mm: number | null;
  ended: "log_end" | "moved" | "released";
}

export interface ContactLogCheck {
  schema: "formamech.contact-log-check-v1";
  verdict: "clear" | "slip" | "jam" | "slip_and_jam" | "slip_unclear";
  robot: string | null;
  input_path: string;
  log: { sha256: string; sample_count: number; duration_s: number; sample_interval_s: number };
  contact: {
    normal_axis: string;
    chosen_by: "log" | "argument";
    least_force_n: number;
    largest_pressing_force_n: number;
    contact_s: number;
  };
  slip: {
    limit: "friction" | "own_fingertip";
    friction_mu: number;
    friction_from: "argument" | "own_fingertip" | "default";
    highest_use_of_limit: number;
    friction_shown: number;
    /** Off when the sideways force is more than friction on one surface can carry. */
    one_surface: boolean;
    events: SlipEvent[];
    event_count: number;
    sliding_s: number;
    largest_sideways_force_n: number;
    press_with_at_least_n: number | null;
    suggested_press_n: number | null;
    share_outside_measured_squeezes?: number;
    measured_range_n?: number[];
  };
  jam: { checked: boolean; reason: string | null; events: StopEvent[]; event_count: number; jam_count: number };
  settings: {
    min_slip_s: number;
    stall_speed_mm_s: number;
    stall_window_s: number;
    jam_behind_mm: number;
    safety_factor: number;
    tare_s: number;
  };
  series: {
    times_s: number[];
    pressing_force_n: number[];
    sideways_force_n: number[];
    slip_limit_n: number[];
    speed_mm_s: number[] | null;
    commanded_speed_mm_s: number[] | null;
  };
  scope: string;
  receipt_sha256: string;
}

export const isContactLogCheck = (r: unknown): r is ContactLogCheck =>
  typeof r === "object" && r !== null && (r as { schema?: unknown }).schema === "formamech.contact-log-check-v1";
