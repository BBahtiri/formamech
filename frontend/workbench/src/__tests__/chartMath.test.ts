import { describe, expect, it } from "vitest";
import {
  countLabel,
  decadeTicks,
  durationLabel,
  linePath,
  logScale,
  timeTicks,
  winnerRuns,
} from "../lib/chartMath";

describe("chartMath", () => {
  it("logScale maps decades evenly", () => {
    const s = logScale([1, 1000], [0, 300]);
    expect(s(1)).toBeCloseTo(0);
    expect(s(10)).toBeCloseTo(100);
    expect(s(1000)).toBeCloseTo(300);
  });

  it("logScale clamps non-positive values instead of producing NaN", () => {
    const s = logScale([1, 100], [0, 200]);
    expect(Number.isFinite(s(0))).toBe(true);
    expect(Number.isFinite(s(-4))).toBe(true);
  });

  it("decadeTicks are one per power of ten inside the domain", () => {
    expect(decadeTicks(1, 100000)).toEqual([1, 10, 100, 1000, 10000, 100000]);
    expect(decadeTicks(3, 400)).toEqual([10, 100]);
    expect(decadeTicks(0, 10)).toEqual([]);
  });

  it("linePath starts with M and then draws L segments", () => {
    const sx = logScale([1, 10], [0, 100]);
    const sy = logScale([1, 10], [100, 0]);
    expect(linePath([1, 10], [1, 10], sx, sy)).toBe("M0.0,100.0 L100.0,0.0");
    expect(linePath([1, 2, 10, 10, 10], [1, null, 10, null, 1], sx, sy)).toBe("M0.0,100.0 h0 M100.0,0.0 h0 M100.0,100.0");
  });

  it("durationLabel picks a readable unit", () => {
    expect(durationLabel(0.02)).toBe("20 ms");
    expect(durationLabel(45)).toBe("45 s");
    expect(durationLabel(600)).toBe("10 min");
    expect(durationLabel(7200)).toBe("2 h");
    expect(durationLabel(3 * 86400)).toBe("3 d");
  });

  it("countLabel abbreviates thousands and millions", () => {
    expect(countLabel(100)).toBe("100");
    expect(countLabel(1000)).toBe("1k");
    expect(countLabel(100000)).toBe("100k");
    expect(countLabel(1000000)).toBe("1M");
  });

  it("winnerRuns groups consecutive winners", () => {
    expect(winnerRuns(["a", "a", "b", "b", "b", "a"])).toEqual([
      { option: "a", from: 0, to: 1 },
      { option: "b", from: 2, to: 4 },
      { option: "a", from: 5, to: 5 },
    ]);
  });

  it("timeTicks lands on round durations", () => {
    expect(timeTicks(5, 5000)).toEqual([10, 60, 600, 3600]);
    expect(timeTicks(2e5, 3e6)).toEqual([864000]);
  });
});
