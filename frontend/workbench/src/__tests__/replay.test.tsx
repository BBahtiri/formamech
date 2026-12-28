/**
 * @vitest-environment jsdom
 *
 * The replay page, on the saved study itself, so that the page and the file cannot drift apart.
 */
import "@testing-library/jest-dom/vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import saved from "../../../../docs/assets/validation/part_answers_replay.json?raw";
import page from "../../replay.html?raw";
import { Replay } from "../replay/Replay";
import { answered, bend, summary, unpack, type ReplayData } from "../replay/data";

// No WebGL in jsdom. The viewer shows which fields it was given.
vi.mock("../components/Viewer3D", () => ({
  default: ({ fieldSet }: { fieldSet: { fields: Record<string, unknown> } }) => (
    <div data-testid="viewer">{Object.keys(fieldSet.fields).join(",")}</div>
  ),
}));

const data = JSON.parse(saved) as ReplayData;

test("counts what the study counts, and the setup it took", () => {
  const of = summary(data);
  expect(of).toMatchObject({ loads: 200, answered: 159, declined: 41, otherAsked: 180, otherAnswered: 0 });
  expect(of).toMatchObject({ answeredInside: 158, declinedInside: 29, setupSolves: 49, solves: 90 });
});

test("tells link previews the same counts as the page", () => {
  const { answered: mine, loads } = summary(data);
  expect(page).toContain(`A model answered ${mine} of ${loads} new loads`);
});

test("opens with the result and lets the declined loads be looked at", async () => {
  const user = userEvent.setup();
  render(<Replay data={data} />);
  expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("answered 159 of 200 new loads");
  expect(screen.getByText("saved results, nothing is computed here")).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "Sent to the solver (41)" }));
  const loads = screen.getByRole("region", { name: /Pick any of the 200 loads/ });
  expect(within(loads).getAllByTestId(/^load-/)).toHaveLength(41);
  expect(loads).toHaveTextContent("The model would not answer because the forces in the predicted shape");
  const table = within(loads).getByRole("table", { name: "The model and FEM on this load" });
  expect(table).toHaveTextContent("Model, not handed out");

  await user.click(within(loads).getByRole("button", { name: "Next load" }));
  const second = data.loads.flatMap((l, i) => (answered(l) ? [] : [i]))[1] as number;
  expect(within(loads).getByRole("heading", { level: 3 })).toHaveTextContent(`Load ${second + 1}`);
});

test("shows what a change to the part does", async () => {
  const user = userEvent.setup();
  render(<Replay data={data} />);
  const changes = screen.getByRole("region", { name: /Change something else/ });
  // The moved support comes first.
  expect(changes).toHaveTextContent("it was trained with supports in other places");
  await user.click(within(changes).getByRole("button", { name: "Force reversed: 0 of 20" }));
  expect(changes).toHaveTextContent(`This is load ${data.reversed.of + 1}, which was answered`);
  await user.click(within(changes).getByRole("button", { name: "Finer mesh: 0 of 20" }));
  expect(changes).toHaveTextContent("only its numbers are shown");
});

test("bends the surface and keeps the held face where it is", () => {
  const load = data.loads[0]!;
  const nodes = data.surface.nodes_mm.length;
  const { stress, moved } = unpack(load.picture, nodes);
  expect(stress).toHaveLength(2);
  expect(moved[0]).toHaveLength(nodes * 3);
  // The picture cannot show more stress than the largest node of the whole part has.
  expect(Math.max(...stress[1]!)).toBeLessThanOrEqual(load.fem.peak_von_mises_mpa * 1.001);
  const drawn = bend(data.surface, load.picture, data.surface, ["model_stress_mpa", "fem_stress_mpa"], 0);
  expect(Object.keys(drawn.fieldSet.fields)).toEqual(["model_stress_mpa", "fem_stress_mpa", "model_minus_fem_mpa"]);
  const [held, pushed] = drawn.marks;
  held!.forEach((v, k) => expect(v).toBeCloseTo(data.surface.held_mm[k]!, 6));
  expect(pushed).not.toEqual(data.surface.pushed_mm);
  expect(() => unpack(load.picture, nodes + 1)).toThrow("does not fit");
});
