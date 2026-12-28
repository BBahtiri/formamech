import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ImportedBrief, SharpCornerDoc } from "../api/types";
import { SharpCorners } from "../components/PeakStress";
import { RoundCorners } from "../components/RoundCorners";

const json = (data: unknown) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });

const rounded = (brief: ImportedBrief, radius_mm = 1) => ({
  step_file: "study_3d/geometry_3d/bracket-rounded.step",
  corners: [{ faces: ["face-0008", "face-0009"], radius_mm }],
  brief,
});

/** The server takes the call and answers with this. */
function server(answer: { ok: boolean; result?: unknown; error_message?: string }) {
  const sent: unknown[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      if (!url.includes("/capabilities/design.round_corners_3d/invoke")) throw new Error(`unexpected ${url}`);
      sent.push(JSON.parse(String(init?.body)).arguments);
      return json({ result: null, error_message: null, ...answer });
    }),
  );
  return sent;
}

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe("RoundCorners", () => {
  it("rounds the corners of the check by what they need, and offers the next check", async () => {
    const sent = server({ ok: true, result: rounded({ status: "carried", faces: { "face-0002": ["face-0003"] } }) });
    const again = vi.fn();
    wrap(<RoundCorners workspace="study_3d" count={1} onCheckAgain={again} />);
    await userEvent.click(screen.getByRole("button", { name: "Round it in the CAD file" }));
    expect(await screen.findByText(/1 mm between face-0008 and face-0009/)).toBeInTheDocument();
    expect(sent).toEqual([{ workspace_dir: "study_3d" }]);
    expect(screen.getByText("study_3d/geometry_3d/bracket-rounded.step")).toBeInTheDocument();
    expect(screen.getByText(/supports, loads and material were kept/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Check it again" }));
    expect(again).toHaveBeenCalledOnce();
  });

  it("says what a smaller loaded face did to the load", async () => {
    const note = "The loaded face face-0002 is 17% smaller here. It was given 2.4 MPa instead of 2 MPa.";
    server({ ok: true, result: rounded({ status: "carried", faces: {}, warnings: [note] }) });
    wrap(<RoundCorners workspace="study_3d" count={1} />);
    await userEvent.click(screen.getByRole("button", { name: "Round it in the CAD file" }));
    expect(await screen.findByRole("note")).toHaveTextContent(note);
  });

  it("sends a radius of your own, and none that is no radius", async () => {
    const sent = server({ ok: true, result: rounded({ status: "carried", faces: {} }, 2.5) });
    wrap(<RoundCorners workspace="study_3d" count={2} />);
    const go = screen.getByRole("button", { name: "Round them in the CAD file" });
    await userEvent.type(screen.getByLabelText("Radius (mm)"), "0");
    expect(go).toBeDisabled();
    await userEvent.clear(screen.getByLabelText("Radius (mm)"));
    await userEvent.type(screen.getByLabelText("Radius (mm)"), "2.5");
    await userEvent.click(go);
    expect(await screen.findByText(/Check the part again/)).toBeInTheDocument();
    expect(sent).toEqual([{ workspace_dir: "study_3d", radius_mm: 2.5 }]);
  });

  it("does not offer a check when the supports and loads were lost, and says why", async () => {
    server({ ok: true, result: rounded({ status: "lost", reason: "face-0002 is not at the same place on the changed part" }) });
    wrap(<RoundCorners workspace="study_3d" count={1} onCheckAgain={() => undefined} />);
    await userEvent.click(screen.getByRole("button", { name: "Round it in the CAD file" }));
    expect(await screen.findByText(/face-0002 is not at the same place/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "State them again" })).toHaveAttribute("href", "/p/geometry");
    expect(screen.queryByRole("button", { name: "Check it again" })).not.toBeInTheDocument();
  });

  it("shows why a corner cannot be rounded and lets the person try another radius", async () => {
    server({ ok: false, error_message: "there is no room for this radius: 60 mm between face-0008 and face-0009" });
    wrap(<RoundCorners workspace="study_3d" count={1} />);
    await userEvent.click(screen.getByRole("button", { name: "Round it in the CAD file" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("no room for this radius");
    expect(screen.getByRole("button", { name: "Round it in the CAD file" })).toBeEnabled();
  });
});

describe("SharpCorners", () => {
  const corner = (radius_mm: number): SharpCornerDoc => ({
    faces: ["face-0008", "face-0009"],
    angle_deg: 270,
    xyz_mm: [6, 3, 6],
    element_size_mm: 0.6,
    stress_mpa: { nominal: 292 },
    radius_mm,
  });

  it("offers to round only what is too sharp, and only on a part that is still here", () => {
    const view = wrap(<SharpCorners corners={[corner(0.9)]} assumed={0.05} workspace="study_3d" />);
    expect(screen.getByRole("button", { name: "Round it in the CAD file" })).toBeInTheDocument();
    view.unmount();
    const enough = wrap(<SharpCorners corners={[corner(0.04)]} assumed={0.05} workspace="study_3d" />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    enough.unmount();
    wrap(<SharpCorners corners={[corner(0.9)]} assumed={0.05} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});
