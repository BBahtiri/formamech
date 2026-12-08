import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import type { Project } from "../api/types";
import { GuidedStart, guidedSteps } from "../components/GuidedStart";
import { routeTitle } from "../shell/Shell";

const project = (over: Partial<Project> = {}): Project => ({
  name: "p",
  root: "/p",
  created_at: null,
  geometry: [],
  previews: [],
  results: [],
  stale_results: [],
  bundles: [],
  receipts: [],
  ledger: { serving: false, harness: false },
  legacy: { two_d: false, three_d: false },
  job_count: 0,
  next_action: { page: "geometry", title: "Add geometry", detail: "" },
  ...over,
});

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("guided start", () => {
  it("starts with the part and moves on once there is one", () => {
    expect(guidedSteps(project()).map((s) => s.done)).toEqual([false, false]);
    expect(guidedSteps(project({ geometry: [{ path: "g.step", kind: "step", bytes: 1 }] })).map((s) => s.done)).toEqual([
      true,
      false,
    ]);
  });

  it("offers one action for the current step only", () => {
    wrap(<GuidedStart project={project()} />);
    expect(screen.getByRole("button", { name: "Use a sample block" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Open Analysis/ })).toBeNull();
    expect(screen.getByText("0 of 2 done")).toBeInTheDocument();
  });

  it("points to the analysis when a part exists", () => {
    wrap(<GuidedStart project={project({ geometry: [{ path: "g.step", kind: "step", bytes: 1 }] })} />);
    expect(screen.queryByRole("button", { name: "Use a sample block" })).toBeNull();
    expect(screen.getByRole("link", { name: /Open Analysis/ })).toHaveAttribute(
      "href",
      "/p/analysis?physics=fem.solve_3d_solid",
    );
  });
});

describe("route titles", () => {
  const pages = [{ id: "validate", title: "Validate" }];
  it("names the page, the capability or the area", () => {
    expect(routeTitle("/p/validate", pages)).toBe("Validate · FormaMech");
    expect(routeTitle("/c/fem.solve_3d_solid", pages)).toBe("fem.solve_3d_solid · FormaMech");
    expect(routeTitle("/jobs/abc", pages)).toBe("Jobs · FormaMech");
    expect(routeTitle("/", pages)).toBe("Home · FormaMech");
  });
});
