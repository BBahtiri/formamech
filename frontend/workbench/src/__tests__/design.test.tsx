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

  const meshCheck = (status: string, reason: string) => ({
    status,
    reason,
    design_mesh: { nodes: 45, max_displacement_mm: 0.33, compliance_mj: 21.7 },
    meshes: [
      { nodes: 200, max_displacement_mm: 0.9, compliance_mj: 61, change: null },
      { nodes: 420, max_displacement_mm: 0.91, compliance_mj: 62, change: 0.016 },
    ],
  });

  it("shows the finer-mesh numbers of a topology result next to the optimiser's", () => {
    show({
      ...base,
      result: {
        schema: "formamech.topology-opt-3d-v1",
        state: "CERTIFIED",
        claim_level: "SINGLE_POINT_VERIFIED",
        certified_fem_compliance_mj: 62,
        certified_max_displacement_mm: 0.91,
        mesh_check: meshCheck("HOLDS", "on a mesh of 420 nodes the part moves 0.91 mm"),
      },
    });
    expect(screen.getByText("verified by FEM on finer meshes")).toBeInTheDocument();
    expect(screen.getByText("21.7 mJ on the optimiser's mesh")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Solves on finer meshes" })).toBeInTheDocument();
  });

  it("does not call a topology result verified while its numbers still change", () => {
    show({
      ...base,
      error_code: "STILL_CHANGES_ON_FINER_MESH",
      result: {
        schema: "formamech.topology-opt-3d-v1",
        state: "CERTIFIED",
        claim_level: "NOT_VERIFIED",
        certified_fem_compliance_mj: 62,
        certified_max_displacement_mm: 0.91,
        mesh_check: meshCheck("STILL_CHANGES", "the numbers still changed by 12 % on the finest mesh"),
      },
    });
    expect(screen.getByText("not verified, still changes on a finer mesh")).toBeInTheDocument();
    expect(screen.getByText("Compliance, not verified")).toBeInTheDocument();
    expect(screen.queryByText("Verified compliance (FEM)")).not.toBeInTheDocument();
  });

  it("says when a shape breaks its limit on a finer mesh", () => {
    show({
      ...base,
      error_code: "LIMIT_EXCEEDED_ON_FINER_MESH",
      result: {
        schema: "formamech.ffd-shape-opt-3d-v1",
        min_det_j: 0.4,
        optimized_max_displacement_mm: 0.33,
        initial_max_displacement_mm: 0.2,
        mesh_check: meshCheck("EXCEEDS_LIMIT", "on a mesh of 420 nodes the part moves 0.91 mm, over the limit of 0.5 mm"),
      },
    });
    expect(screen.getByText("over the limit on a finer mesh")).toBeInTheDocument();
    expect(screen.getByText("Max displacement, finest mesh")).toBeInTheDocument();
    expect(screen.getByText("optimiser's mesh: 0.33 mm, before reshaping 0.2 mm")).toBeInTheDocument();
    expect(screen.getByRole("table", { name: "Solves on finer meshes" })).toBeInTheDocument();
  });

  it("says why a shape's numbers hold", () => {
    show({
      ...base,
      result: {
        schema: "formamech.ffd-shape-opt-3d-v1",
        min_det_j: 0.4,
        mesh_check: meshCheck("HOLDS", "on a mesh of 420 nodes the part moves 0.91 mm"),
      },
    });
    expect(screen.getByText("holds on finer meshes")).toBeInTheDocument();
    expect(screen.getByText("On a mesh of 420 nodes the part moves 0.91 mm.")).toBeInTheDocument();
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
