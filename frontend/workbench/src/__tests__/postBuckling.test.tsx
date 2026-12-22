import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { Envelope, FieldSet, PreviewMesh } from "../api/types";
import { CurveChart } from "../components/CurveChart";
import { PostBucklingResult } from "../components/PostBucklingResult";

vi.mock("../components/Viewer3D", () => ({
  default: ({ fieldSet, trueScale }: { fieldSet: FieldSet; trueScale?: boolean }) => (
    <div data-testid="viewer-3d" data-true-scale={String(trueScale)}>
      {fieldSet.path}
    </div>
  ),
}));

const document = (over: Record<string, unknown> = {}) => ({
  schema: "formamech.post-buckling-3d-result-v1",
  workspace_dir: "arch",
  converged: true,
  meaning: "The part gives way at 0.5 times the stated load.",
  total_load_n: 200,
  linear_buckling_factor: 0.8,
  imperfection_mm: 0.1,
  limit_load_factor: 0.5,
  limit_step: 2,
  ended_by: "displacement",
  max_load_factor_reached: 0.5,
  path: {
    load_factor: [0, 0.3, 0.5, 0.2],
    load_n: [0, 60, 100, 40],
    load_displacement_mm: [0, 1, 2, 3],
  },
  peak_von_mises_mpa_at_end: 30,
  peak_von_mises_mpa_at_limit: 12,
  allowable_von_mises_mpa: 40,
  fields_npz: "arch/results_3d/post_buckling_end.npz",
  limit_fields_npz: "arch/results_3d/post_buckling_limit.npz",
  receipt_sha256: "ab".repeat(32),
  ...over,
});

const envelope = (result: Record<string, unknown>, over: Partial<Envelope> = {}): Envelope => ({
  ok: true,
  capability: "fem.solve_post_buckling_3d",
  dry_run: false,
  result,
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: "ab".repeat(32),
  wall_time_s: 2,
  budget: {},
  ...over,
});

const show = (env: Envelope) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PostBucklingResult env={env} />
    </QueryClientProvider>,
  );

const stat = (label: string) => screen.getByText(label).previousSibling;

beforeEach(() => {
  vi.spyOn(api, "artifactJson").mockResolvedValue({ nodes_mm: [], triangles: [] } as unknown as PreviewMesh);
  vi.spyOn(api, "fields").mockImplementation((path) =>
    Promise.resolve({ path, fields: {} }),
  );
});
afterEach(() => vi.restoreAllMocks());

describe("PostBucklingResult", () => {
  it("says at which load the part gives way, against linear buckling and the allowed stress", () => {
    show(envelope(document()));
    expect(screen.getByText("The part gives way at 0.5 times the stated load.")).toBeInTheDocument();
    expect(stat("Gives way at (N)")).toHaveTextContent("100");
    expect(screen.getByText("0.5 times your load")).toBeInTheDocument();
    expect(stat("Linear buckling load (N)")).toHaveTextContent("160");
    expect(stat("Largest stress as it gives way (MPa)")).toHaveTextContent("12");
    expect(screen.getByText("your brief allows 40 MPa")).toBeInTheDocument();
  });

  it("marks that point on the curve and draws the stated load", () => {
    show(envelope(document()));
    const chart = screen.getByRole("img", { name: /Load against travel/ });
    expect(chart).toHaveTextContent("gives way");
    expect(chart).toHaveTextContent("your load");
  });

  it("draws the part at true scale, as it gives way and at the end", async () => {
    show(envelope(document()));
    const viewer = await screen.findByTestId("viewer-3d");
    expect(viewer).toHaveTextContent("post_buckling_limit.npz");
    expect(viewer).toHaveAttribute("data-true-scale", "true");
    await userEvent.click(screen.getByRole("tab", { name: "At the end of the path" }));
    expect(await screen.findByText("arch/results_3d/post_buckling_end.npz")).toBeInTheDocument();
  });

  it("does not name a limit for a part that carried its load", async () => {
    show(
      envelope(
        document({
          meaning: "The part carried 2 times the stated load without giving way.",
          limit_load_factor: null,
          limit_step: null,
          max_load_factor_reached: 2,
          linear_buckling_factor: null,
          peak_von_mises_mpa_at_limit: null,
          limit_fields_npz: null,
          allowable_von_mises_mpa: null,
        }),
      ),
    );
    expect(stat("Carried without giving way (N)")).toHaveTextContent("400");
    expect(stat("Linear buckling load (N)")).toHaveTextContent("none found");
    expect(stat("Largest stress at the end (MPa)")).toHaveTextContent("30");
    expect(screen.queryByText("gives way")).not.toBeInTheDocument();
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
    expect(await screen.findByTestId("viewer-3d")).toHaveTextContent("post_buckling_end.npz");
  });

  it("stays away from dry runs and other results", () => {
    const { container } = show(envelope(document(), { dry_run: true }));
    expect(container).toBeEmptyDOMElement();
    const other = show(envelope(document(), { capability: "fem.solve_3d_solid" }));
    expect(other.container).toBeEmptyDOMElement();
  });
});

describe("CurveChart", () => {
  it("makes room for a level above the curve", () => {
    render(<CurveChart x={[0, 1]} y={[0, 10]} xLabel="mm" yLabel="N" label="curve" levels={[{ y: 50, label: "your load" }]} />);
    const y = Number(screen.getByText("your load").getAttribute("y"));
    expect(y).toBeGreaterThan(0);
  });
});
