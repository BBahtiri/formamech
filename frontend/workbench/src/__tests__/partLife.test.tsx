import { fireEvent, render as renderAlone, screen, within } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { PartLifeView } from "../components/PartLifeView";
import {
  type PartLife,
  againstOneWalk,
  hardestWalks,
  isPartLife,
  lifeVerdict,
  likelyRange,
  lookAtWorst,
  stepsInWords,
  walksCsv,
} from "../lib/partLife";
// A real report: an 80 x 10 x 6 mm bracket on the demo biped's pelvis with 0 to 1 kg at its end, 16 walks.
import fixture from "./partLife.fixture.json";

const report = fixture as unknown as PartLife;
const render = (ui: ReactElement) => renderAlone(<MemoryRouter>{ui}</MemoryRouter>);
const finite: PartLife = {
  ...report,
  life: { ...report.life, steps_to_crack: 2.5e6, likely_from: 1.2e6, likely_to: 6e6, walking_hours: 520, damage: 4 },
  one_walk: { ...report.one_walk, steps_to_crack: 4e7, times_the_damage: 16 },
};

describe("life of the part over varied walks", () => {
  it("shows the life, what one walk would have said, what wears the part and the scope", () => {
    render(<PartLifeView result={finite} />);
    expect(isPartLife(report)).toBe(true);
    expect(screen.getByText("2.50e+6 steps")).toBeInTheDocument();
    expect(screen.getByText(/90% range for other walks like these: 1.20e\+6 steps to 6.00e\+6 steps. About 520 hours/)).toBeInTheDocument();
    expect(screen.getByText("4.00e+7 steps")).toBeInTheDocument();
    expect(screen.getByText(/a step of the varied walks does 16 times the damage/)).toBeInTheDocument();
    const wear = screen.getByText("What wears the part most").parentElement as HTMLElement;
    expect(within(wear).getByText("Payload")).toBeInTheDocument();
    expect(screen.getByText(/the scatter of the material/)).toBeInTheDocument();
    const own = screen.getByText("Its own vibration").parentElement as HTMLElement;
    expect(within(own).getByText("7.5% more")).toBeInTheDocument();
  });

  it("draws every walk against what the person picks", () => {
    render(<PartLifeView result={report} />);
    expect(screen.getByRole("img", { name: "Highest stress in the part in each walk against its payload" })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Compare the walks by"), { target: { value: "push_n" } });
    const chart = screen.getByRole("img", { name: "Highest stress in the part in each walk against its push" });
    // Every walk and the middle one that is repeated.
    expect(chart.querySelectorAll("circle")).toHaveLength(report.walks.length + 1);
  });

  it("lists the hardest walks and leads to the first of them", () => {
    const look = vi.fn();
    render(<PartLifeView result={report} onLookAtWorst={look} />);
    const rows = within(screen.getByRole("table", { name: "The walks that did the most to the part" })).getAllByRole("row");
    expect(rows).toHaveLength(6);
    expect(within(rows[1] as HTMLElement).getByText(String(report.worst_walk))).toBeInTheDocument();
    const link = screen.getByRole("link", { name: `Look at walk ${report.worst_walk}, the hardest on the part` });
    expect(link).toHaveAttribute("href", "/p/robotics?controller=robot#vt-control.humanoid_walk");
    fireEvent.click(link);
    expect(look).toHaveBeenCalledOnce();
  });

  it("fills the walk with the hardest one and leaves nothing of the last payload or push", () => {
    const patch = lookAtWorst(report, { version: 3, apply: (f) => f });
    expect(patch.version).toBe(4);
    const form = patch.apply({ mujoco_check: true, payload: { mass_kg: 9 }, push: { force_n: [1, 0, 0] } });
    expect(form).toEqual({ mujoco_check: true, ...report.look_at_worst.arguments });
    expect(form["part_health"]).toBe(true);
    const bare = { ...report, look_at_worst: { ...report.look_at_worst, arguments: { steps: 4 } } };
    expect(lookAtWorst(bare, null).apply({ payload: { mass_kg: 9 }, push: {} })).toEqual({ steps: 4 });
  });

  it("does not claim more than was counted", () => {
    const most = report.life.most_counted;
    expect(stepsInWords(most, most)).toBe("over 1.00e+12 steps");
    expect(stepsInWords(null, most)).toBe("less than one step");
    expect(likelyRange({ ...report, life: { ...report.life, likely_from: most, likely_to: most } })).toMatch(/is beyond that too$/);
    expect(againstOneWalk(report)).toMatch(/both last longer than is counted$/);
    expect(againstOneWalk({ ...finite, one_walk: { ...finite.one_walk, times_the_damage: 0.25 } })).toMatch(/does 4 times less damage$/);
    expect(againstOneWalk({ ...finite, one_walk: { ...finite.one_walk, times_the_damage: null } })).toBe("the middle of every range, without a push");
  });

  it("names a verdict that could not be given and says why", () => {
    const refused: PartLife = { ...report, verdict: "REFUSED", reasons: ["only 9 of 16 walks got there (7 fell)"] };
    expect(lifeVerdict(refused)).toEqual({ label: "not judged", tone: "unverified" });
    expect(lifeVerdict({ ...report, verdict: "FAIL" }).tone).toBe("refused");
    render(<PartLifeView result={{ ...refused, wear: refused.wear.map((w) => ({ ...w, clear: false })) }} />);
    expect(screen.getByText("not judged")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Why" })).getByText(/only 9 of 16 walks got there/)).toBeInTheDocument();
    expect(screen.getByText("nothing stands out")).toBeInTheDocument();
  });

  it("says when the hardest walk stopped on the way", () => {
    const stopped = report.walks.map((w, i) => (i + 1 === report.worst_walk ? { ...w, walked: false, end: "stopped: capture point too far" } : w));
    render(<PartLifeView result={{ ...report, walks: stopped }} />);
    expect(screen.getByText("stopped: capture point too far")).toBeInTheDocument();
  });

  it("marks a walk that fell and keeps it out of the damage", () => {
    const [first, ...rest] = report.walks;
    const fell = { ...(first as PartLife["walks"][number]), walked: false, end: "fell: leaned past 45 deg", damage_share: null };
    const withFall = { ...report, walks: [fell, ...rest] };
    expect(hardestWalks(withFall, 99).at(-1)?.number).toBe(1);
    render(<PartLifeView result={withFall} />);
    // In the legend and in the numbers behind the chart.
    expect(screen.getAllByText("Walk that stopped or fell").length).toBeGreaterThan(0);
    expect(walksCsv(withFall).split("\n")[0]).toBe(
      "walk,payload_kg,step_length_mm,single_support_s,push_n,push_direction_deg,push_start_s,steps,got_there,peak_von_mises_mpa,damage_share",
    );
    expect(walksCsv(withFall).split("\n")[1]).toMatch(/,0,[\d.]+,$/);
  });
});
