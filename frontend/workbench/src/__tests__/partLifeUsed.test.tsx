import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render as renderAlone, screen, waitFor, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { PartLifeUsedView } from "../components/PartLifeUsedView";
import { capabilityLabel } from "../lib/labels";
import {
  LIFE_STATES,
  PART_LIFE_USED,
  type PartLifeUsed,
  countAgain,
  hoursInWords,
  isPartLifeUsed,
  shareInWords,
  usedInWords,
} from "../lib/partLifeUsed";
// A real report: a bracket on the demo biped's pelvis with 3 kg, one simulated walk and two noisy logs of it.
import fixture from "./partLifeUsed.fixture.json";

const report = fixture as unknown as PartLifeUsed;
const worn: PartLifeUsed = {
  ...report,
  life: { ...report.life, state: "plan", used: 0.2, used_range: [0.05, 0.8], hours: 900, hours_left: 3600, hours_left_range: [225, 17100], shares: [0.9, 0.0999, 0.0001] },
};
const render = (ui: ReactElement) =>
  renderAlone(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
const answer = (result: unknown, ok = true) =>
  vi.spyOn(api, "invoke").mockResolvedValue({ ok, result, error_message: ok ? null : "entry must be from 1 to 2" } as never);

describe("life the part on the robot has used", () => {
  afterEach(() => vi.restoreAllMocks());

  it("says what to do, how much is used and how many hours are left, with the range", () => {
    render(<PartLifeUsedView result={worn} />);
    expect(isPartLifeUsed(report)).toBe(true);
    expect(capabilityLabel(PART_LIFE_USED)).toBe("How much of its life your part has used");
    expect(screen.getByText("plan to replace it")).toBeInTheDocument();
    expect(screen.getByText("Replace the part at the next service.")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /where 100% is the start of a crack: 20% \(5% to 80%\) used/ })).toBeInTheDocument();
    expect(screen.getByText("at least 225 h")).toBeInTheDocument();
    expect(screen.getByText(/The middle one lasts 3,600 h, one in ten over 17,100 h/)).toBeInTheDocument();
    expect(screen.getByText(/does not find a crack/)).toBeInTheDocument();
  });

  it("does not claim more than was counted", () => {
    render(<PartLifeUsedView result={report} />);
    expect(screen.getByText("more than 1,100 years")).toBeInTheDocument();
    expect(usedInWords(report)).toBe("under 0.1%");
    expect(shareInWords(0)).toBe("none");
    expect(shareInWords(0.0345)).toBe("3.5%");
    expect(shareInWords(1e9)).toBe("over 1,000%");
    expect(hoursInWords(3.46, 1e7)).toBe("3.5 h");
    expect(hoursInWords(20_000, 1e7)).toBe("2 years");
  });

  it("lists the logs with their share and says which one was too slow", () => {
    render(<PartLifeUsedView result={worn} />);
    const rows = within(screen.getByRole("table", { name: "The logs that were counted" })).getAllByRole("row");
    expect(rows).toHaveLength(4);
    const [, first, second, third] = rows as HTMLElement[];
    expect(within(first as HTMLElement).getByText(/Simulated run/)).toBeInTheDocument();
    expect(within(first as HTMLElement).getByText("90%")).toBeInTheDocument();
    expect(within(second as HTMLElement).getByText("real1.csv")).toBeInTheDocument();
    expect(within(second as HTMLElement).queryByText(/needs/)).toBeNull();
    expect(within(third as HTMLElement).getByText("100 Hz")).toBeInTheDocument();
    expect(within(third as HTMLElement).getByText("needs 157 Hz")).toBeInTheDocument();
    expect(within(third as HTMLElement).getByText("under 0.1%")).toBeInTheDocument();
  });

  it("names what makes the range wide and what to do about it, the largest first", () => {
    render(<PartLifeUsedView result={report} />);
    const items = within(screen.getByRole("region", { name: "What would narrow the range" })).getAllByRole("listitem");
    expect(items[0]).toHaveTextContent("Shocks between two samples of the log (up to 110 times the damage): log 160 times a second or more");
    expect(items).toHaveLength(report.narrower.length);
  });

  it("forgets a log and shows the record without it", async () => {
    const without = { ...worn, entries: worn.entries.slice(0, 2), life: { ...worn.life, state: "fine" }, action: "forget" };
    const invoke = answer(without);
    render(<PartLifeUsedView result={worn} />);
    fireEvent.click(screen.getByRole("button", { name: "Forget log 3" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Forget log 3" })).toBeNull());
    expect(invoke).toHaveBeenCalledWith(PART_LIFE_USED, { robot: worn.robot_file, action: "forget", entry: 3 }, false);
    expect(screen.getByText("fine")).toBeInTheDocument();
  });

  it("keeps the record and says why when a change is refused", async () => {
    answer(null, false);
    render(<PartLifeUsedView result={worn} />);
    fireEvent.click(screen.getByRole("button", { name: "Forget log 1" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("entry must be from 1 to 2");
    expect(screen.getByRole("button", { name: "Forget log 3" })).toBeInTheDocument();
  });

  it("asks before it starts a new part at zero, and then shows what the old one did", async () => {
    const old = { mesh_sha256: "ab", runs: 3, hours: 900, used: 0.2, used_range: [0.05, 0.8], record_sha256: "cd" };
    const invoke = answer({ ...worn, action: "new_part", entries: [], narrower: [], warnings: [], earlier_parts: [old] });
    render(<PartLifeUsedView result={worn} />);
    fireEvent.click(screen.getByRole("button", { name: "The part was replaced" }));
    expect(invoke).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Start at zero" }));
    expect(await screen.findByText("nothing counted yet")).toBeInTheDocument();
    expect(screen.getByText(/Parts before this one: 3 logs over 900 h, at most 80% used/)).toBeInTheDocument();
  });

  it("puts a log back into the form with what it was counted with, and nothing of the last one", () => {
    const [first, second] = report.entries;
    if (!first || !second) throw new Error("the fixture has three logs");
    const patch = countAgain(second, { version: 2, apply: (f) => f });
    expect(patch.version).toBe(3);
    expect(patch.apply({ entry: 2, imu_link: "x", payload: { mass_kg: 9 }, robot: "r" })).toEqual({
      robot: "r",
      action: "add",
      log_path: "real1.csv",
      times: 1000,
      payload: second.payload,
    });
    const hung = { ...first, payload: null, how: { ...first.how, imu_link: "pelvis" }, reading: { ...first.reading, imu: "none" as const } };
    expect(countAgain(hung, null).apply({})).toMatchObject({ imu_link: "pelvis", base_is_fixed: true });
  });

  it("has words for every state", () => {
    for (const s of Object.values(LIFE_STATES)) expect(s.todo).toMatch(/\.$/);
  });
});
