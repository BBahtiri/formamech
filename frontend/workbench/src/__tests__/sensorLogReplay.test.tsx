import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ReplayResult, isReplay, replayTone, runs, type ReplayDoc, type ReplayFrame } from "../components/SensorLogReplay";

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

  it("says when the replay stopped at its time limit", () => {
    render(<ReplayResult doc={{ ...DOC, window: { ...DOC.window, moments_replayed: 3, stopped_at_time_limit: true } }} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Stopped at the time limit after 3 of 5 moments");
    expect(screen.queryByRole("button", { name: "Reconstruct the highest-stress moment" })).toBeNull();
  });
});
