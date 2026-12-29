import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import {
  ReplayResult,
  isReplay,
  replayTone,
  runs,
  trackingTone,
  type ReplayDoc,
  type ReplayFrame,
  type TrackFrame,
  type TrackingDoc,
} from "../components/SensorLogReplay";

const frame = (i: number, verdict: ReplayFrame["verdict"], load: number | null, reason: string | null = null): ReplayFrame => ({
  row: i,
  t_s: 0.5 * i,
  verdict,
  reason,
  loads:
    load === null
      ? []
      : [{ face_tag: "face-0002", kind: "force", force_n: [0, 0, -load], magnitude_n: load, magnitude_90_n: [load - 10, load + 10] }],
  peak_von_mises_mpa: load === null ? null : { mean: load / 5, p05: load / 5 - 1, p95: load / 5 + 1 },
  safety_factor: load === null ? null : 355 / (load / 5),
});

const FRAMES = [
  frame(0, "IDENTIFIED", 100),
  frame(1, "IDENTIFIED", 300),
  frame(2, "GAP", null, "a channel has no reading at this moment"),
  frame(3, "REFUSED", null, "no hypothesis predicts the held-out readings; furthest off: SG01"),
  frame(4, "IDENTIFIED", 500),
];

const DOC: ReplayDoc = {
  schema: "formamech.sensor-log-replay-v1",
  frames: FRAMES,
  summary: {
    moments: 5,
    verdicts: { IDENTIFIED: 3, GAP: 1, REFUSED: 1 },
    highest_peak_von_mises: { t_s: 2, mean: 100, p95: 101, safety_factor: 3.55 },
    largest_load_n: { "face-0002": 500 },
  },
  window: { rows_in_window: 5, moments_selected: 5, moments_replayed: 5, stopped_at_time_limit: false },
  channels: [{ sensor_id: "SG01", column: "SG01", sigma: 2e-6, sigma_source: "estimated from the log (second differences along time)" }],
  references: [
    {
      face_tag: "face-0002",
      column: "LC1_kN",
      component: "magnitude",
      moments_compared: 3,
      moments_face_not_loaded: 0,
      rms_error_n: 4.5,
      max_abs_error_n: 7,
      inside_90_band: 3,
      series: FRAMES.map((f) => ({ t_s: f.t_s, measured_n: 100 * (f.row + 1), identified_n: f.loads[0]?.magnitude_n ?? null })),
    },
  ],
  log: { file: "log.csv", rows: 5, time_column: "t_s" },
  calibration: null,
  allowable_von_mises_mpa: 355,
  csv_path: "box/identification/sensor_log_replay.csv",
  peak_readings_path: "box/identification/sensor_log_replay_peak_readings.csv",
  epistemic_scope: "Each moment is a numerical inference ... not an experimental validation of the model.",
  receipt_sha256: "a".repeat(64),
  note: "",
};

describe("runs", () => {
  it("breaks a series where a moment has no value", () => {
    expect(runs([1, 2, null, null, 3, 4, 5, null, 6])).toEqual([
      [0, 1],
      [4, 6],
      [8, 8],
    ]);
    expect(runs([null, null])).toEqual([]);
  });
});

describe("ReplayResult", () => {
  it("shows how many moments were identified, the load cell check and why the rest were not", async () => {
    const onUsePeak = vi.fn();
    expect(isReplay(DOC)).toBe(true);
    expect(replayTone(DOC).label).toBe("3 of 5 moments identified");
    render(<ReplayResult doc={DOC} onUsePeak={onUsePeak} />);
    expect(screen.getByText("3 of 5 moments identified")).toBeInTheDocument();
    expect(screen.getByText("4.5 N RMS")).toBeInTheDocument();
    expect(screen.getByText("3 of 3 inside the 90% band")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Identified load over time" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Peak von Mises stress over time" })).toBeInTheDocument();
    const why = screen.getByRole("table", { name: "Moments not identified" });
    expect(within(why).getByText(/furthest off: SG01/)).toBeInTheDocument();
    expect(within(why).getByText("gap in the log")).toBeInTheDocument();
    expect(screen.getByText(/not an experimental validation/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Reconstruct the highest-stress moment" }));
    expect(onUsePeak).toHaveBeenCalledWith("box/identification/sensor_log_replay_peak_readings.csv");
  });

  it("shows the warnings of the reading, such as a short calibration", () => {
    render(<ReplayResult doc={{ ...DOC, warnings: ["The calibration is short: 20 sets of readings."] }} />);
    expect(screen.getAllByRole("note").map((n) => n.textContent)).toContain("The calibration is short: 20 sets of readings.");
  });

  it("says when the replay stopped at its time limit", () => {
    render(<ReplayResult doc={{ ...DOC, window: { ...DOC.window, moments_replayed: 3, stopped_at_time_limit: true } }} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Stopped at the time limit after 3 of 5 moments");
    expect(screen.queryByRole("button", { name: "Reconstruct the highest-stress moment" })).toBeNull();
  });
});

const tframe = (i: number, verdict: TrackFrame["verdict"], load: number, leftOut: string[] = []): TrackFrame => ({
  row: i,
  t_s: 0.5 * i,
  verdict,
  reason: verdict === "REFUSED" ? "the readings disagree with the predicted loads" : null,
  left_out: leftOut,
  loads: [{ face_tag: "face-0002", kind: "force", force_n: [0, 0, -load], magnitude_n: load, magnitude_90_n: [load - 4, load + 4] }],
  filtered_magnitude_n: { "face-0002": load },
  peak_von_mises_mpa: load / 5,
});

const TRACKING: TrackingDoc = {
  schema: "formamech.sensor-load-tracking-v1",
  status: "TRACKED",
  reason: null,
  epistemic_scope: "Numerical inference over time ... not an experimental validation.",
  explanation: { hypothesis_id: "H01", label: "a force on face-0002; held at face-0001", moments_choosing_it: 3, moments_identified: 3 },
  rows_tracked: 5,
  rows_in_window: 5,
  summary: {
    moments: 5,
    verdicts: { TRACKED: 3, TRACKED_WITHOUT: 2 },
    rate_share_per_step: 0.01,
    consistency: {
      moments_tested: 5,
      share_above_97_5: 0,
      share_below_2_5: 0,
      consistent: true,
      conservative: false,
      biased_channels: [{ sensor_id: "SG07", mean_standardized_innovation: 0.8 }],
    },
    channel_faults: [{ sensor_id: "SG01", moments_left_out: 2, first_t_s: 1.5, last_t_s: 2, persistent: true }],
  },
  references: [{ ...DOC.references[0]!, rms_error_n: 2.1, inside_90_band: 5, moments_compared: 5 }],
  frames: [tframe(0, "TRACKED", 100), tframe(1, "TRACKED", 300), tframe(2, "TRACKED", 400), tframe(3, "TRACKED_WITHOUT", 500, ["SG01"]), tframe(4, "TRACKED_WITHOUT", 500, ["SG01"])],
  csv_path: "box/identification/sensor_log_tracking.csv",
};

describe("TrackingResult", () => {
  it("shows the tracked loads, the gauge left out and the noise check beside the per-moment answer", () => {
    render(<ReplayResult doc={{ ...DOC, tracking: TRACKING }} />);
    expect(trackingTone(TRACKING).label).toBe("tracked, noise model consistent");
    expect(screen.getByText("tracked, noise model consistent")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Tracked load over time" })).toBeInTheDocument();
    expect(screen.getByText("2.1 N RMS")).toBeInTheDocument();
    const faults = screen.getByRole("table", { name: "Gauges left out by the fault test" });
    expect(within(faults).getByText("SG01")).toBeInTheDocument();
    expect(within(faults).getByText(/stays off from then on/)).toBeInTheDocument();
    expect(screen.getByText(/Systematic offset against the model on SG07/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download the tracked loads (CSV)" })).toBeInTheDocument();
  });

  it("says why tracking was not done", () => {
    const refused: TrackingDoc = {
      schema: "formamech.sensor-load-tracking-v1",
      status: "REFUSED",
      reason: "no moment of the log was identified, so there is no explanation of the readings to track",
      epistemic_scope: "",
    };
    render(<ReplayResult doc={{ ...DOC, tracking: refused }} />);
    expect(screen.getByText("not tracked")).toBeInTheDocument();
    expect(screen.getByText(/no explanation of the readings to track/)).toBeInTheDocument();
  });
});
