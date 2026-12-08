import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DesignResult } from "../components/DesignResult";
import type { Envelope } from "../api/types";

const base: Envelope = {
  ok: true,
  capability: "x",
  dry_run: false,
  result: null,
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: null,
  wall_time_s: 0.1,
  budget: {},
};

function show(env: Envelope) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({ path: "x", fields: {} }), { status: 200 })),
  );
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <DesignResult env={env} />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("DesignResult", () => {
  it("shows a verified topology result with honest labels", () => {
    show({
      ...base,
      result: {
        schema: "formamech.topology-opt-3d-v1",
        state: "CERTIFIED",
        claim_level: "SINGLE_POINT_VERIFIED",
        achieved_volume_fraction: 0.55,
        target_volume_fraction: 0.55,
        certified_fem_compliance_mj: 29.99956,
        certified_max_displacement_mm: 0.44457,
        iterations: 8,
        reason: "thresholded 3D solid passed mandatory exact FEM certification",
      },
    });
    expect(screen.getByText("verified by FEM")).toBeInTheDocument();
    expect(screen.getByText("single point verified", { exact: false })).toBeInTheDocument();
    expect(screen.getByText("Material kept")).toBeInTheDocument();
    expect(screen.getByText("Verified compliance (FEM)")).toBeInTheDocument();
  });

  it("explains a refused topology design instead of showing empty numbers", () => {
    show({
      ...base,
      result: {
        schema: "formamech.topology-opt-3d-v1",
        state: "REFUSED",
        claim_level: "NOT_VERIFIED",
        achieved_volume_fraction: 0.5,
        target_volume_fraction: 0.5,
        certified_fem_compliance_mj: null,
        iterations: 30,
        reason: "thresholded 3D solid drops one or more loaded boundary DOFs",
      },
    });
    expect(screen.getByText("not verified, design refused")).toBeInTheDocument();
    expect(screen.getByText(/drops one or more loaded boundary DOFs/)).toBeInTheDocument();
    expect(screen.getByText(/Try fewer iterations/)).toBeInTheDocument();
    expect(screen.queryByText("Verified compliance (FEM)")).not.toBeInTheDocument();
  });

  it("flags a shape with an inverted element", () => {
    show({
      ...base,
      result: {
        schema: "formamech.ffd-shape-opt-3d-v1",
        min_det_j: -0.2,
        rejected_inversions: 3,
        volume_reduction_fraction: 0.29,
        initial_volume_mm3: 1280,
        optimized_volume_mm3: 905,
      },
    });
    expect(screen.getByText("inverted elements")).toBeInTheDocument();
  });

  it("offers the STEP download from the project-relative artifact path", () => {
    show({
      ...base,
      artifact_paths: ["design/part.step"],
      result: {
        schema: "formamech.brep-synthesis-3d-v1",
        step_path: "/abs/elsewhere/design/part.step",
        passed: true,
        watertight: true,
        remeshed_fem_verified: true,
        open_boundary_edge_count: 0,
        volume_mm3: 2304,
        reason: "ok",
      },
    });
    expect(screen.getByText("watertight and verified")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download STEP" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Mesh it and analyse" })).toBeInTheDocument();
  });

  it("renders nothing for a result it does not know or a dry run", () => {
    const a = show({ ...base, result: { schema: "something-else" } });
    expect(a.container).toBeEmptyDOMElement();
    const b = show({ ...base, dry_run: true, result: { schema: "formamech.topology-opt-3d-v1" } });
    expect(b.container.querySelector(".card")).toBeNull();
  });
});
