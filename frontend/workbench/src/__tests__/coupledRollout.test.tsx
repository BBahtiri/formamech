import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Doctor } from "../api/types";
import { ExportCard } from "../components/ExportCard";
import { RolloutView, isCoupledRollout } from "../components/ControllerResults";
import { describeAccelerator } from "../lib/accelerator";
import { type CoupledRollout } from "../lib/robotics";
import { runsAsJob } from "../lib/run";

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const rollout = (over: Partial<CoupledRollout> = {}): CoupledRollout => ({
  batch_size: 4,
  steps: 3,
  device: "cpu",
  total_wall_time_s: 2.5,
  env_steps_per_second: 4.8,
  mean_tool_divergence_mm: 0.9,
  max_tool_divergence_mm: 2.52,
  mean_object_divergence_mm: 0.249,
  used_warp: true,
  receipt_sha256: "ab".repeat(32),
  warnings: [],
  object_backend: "newton",
  object_model: "Newton tetrahedral Neo-Hookean solver",
  newton_installed: true,
  warp_installed: true,
  scenario: {
    kind: "sphere pressing a clamped lattice",
    n_nodes: 75,
    n_tets: 192,
    grid_nodes: [5, 5, 3],
    spacing_mm: 5,
    contact_radius_mm: 10,
    dt_s: 0.0167,
    push_depths_mm: [1.5, 2, 2.5, 3],
  },
  times_s: [0.0167, 0.0333, 0.05],
  tool_divergence_mean_mm: [0, 0.4, 0.9],
  tool_divergence_max_mm: [0, 1.2, 2.52],
  object_divergence_mean_mm: [0, 0.1, 0.249],
  object_divergence_max_mm: [0, 0.3, 0.7],
  tool_z_command_mm: [9, 7, 5],
  tool_z_two_way_mm: [9, 7.4, 5.9],
  peak_reaction_force_n_per_env: [0.84, 4.25, 6.29, 8.59],
  ...over,
});

afterEach(() => vi.unstubAllGlobals());

describe("RolloutView", () => {
  it("shows the headline numbers, three charts and a scope statement for a Newton run", () => {
    wrap(<RolloutView rollout={rollout()} />);
    expect(screen.getByText("Newton solver")).toBeInTheDocument();
    expect(screen.getByText("2.52 mm")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Tool height, commanded and reached" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Tool shortfall over time" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Peak reaction force against push depth" })).toBeInTheDocument();
    expect(screen.getByText(/not your part/)).toBeInTheDocument();
    expect(screen.getByText(/shallower than the node spacing/)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("labels the built-in stand-in and says an elastic solid needs the plugin", () => {
    wrap(
      <RolloutView
        rollout={rollout({ object_backend: "builtin", object_model: "built-in spring-damper stand-in" })}
      />,
    );
    expect(screen.getByText("built-in stand-in")).toBeInTheDocument();
    expect(screen.getByText(/install the Newton plugin for an elastic solid/)).toBeInTheDocument();
  });

  it("raises an alert when the server reports an unstable object model", () => {
    wrap(
      <RolloutView rollout={rollout({ warnings: ["The object model went unstable in at least one environment."] })} />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent(/went unstable/);
  });

  it("says which part was pressed, with the material it assumed and the push that stays stable", () => {
    wrap(
      <RolloutView
        rollout={rollout({
          scenario: {
            ...rollout().scenario,
            kind: "sphere pressing your part, clamped at its bottom",
            scene: "project_part",
            grid_nodes: undefined,
            spacing_mm: undefined,
            workspace_dir: "study_3d",
            n_contact_nodes: 20,
            n_fixed_nodes: 20,
            surface_edge_length_mm: 3,
            contact_point_mm: [0, -1.5, 9],
            youngs_modulus_mpa: 0.05,
            poisson_ratio: 0.45,
          },
        })}
      />,
    );
    const note = screen.getByText(/This is your part from study_3d/);
    expect(note).toHaveTextContent(/20 upward-facing surface nodes at x = 0, y = -1.5 mm/);
    expect(note).toHaveTextContent(/E = 0.05 MPa and Poisson ratio 0.45/);
    expect(note).toHaveTextContent(/the material you typed here/);
    expect(note).toHaveTextContent(/shallower than the surface element length \(3 mm here\)/);
    expect(screen.queryByText(/not your part/)).toBeNull();
  });

  it("skips the force chart when the depths do not match the forces", () => {
    wrap(<RolloutView rollout={rollout({ peak_reaction_force_n_per_env: [1] })} />);
    expect(screen.queryByRole("img", { name: /Peak reaction force/ })).toBeNull();
  });

  it("recognises only this result shape", () => {
    expect(isCoupledRollout(rollout())).toBe(true);
    expect(isCoupledRollout({ closed_loop: {} })).toBe(false);
    expect(isCoupledRollout(null)).toBe(false);
  });
});

describe("runsAsJob", () => {
  it("runs the minute-long Newton co-simulation as a job although it solves no FEM system", () => {
    expect(runsAsJob({ name: "robotics.rollout_newton", cost_class: "ZERO_SOLVE" })).toBe(true);
    expect(runsAsJob({ name: "robotics.import_wrench_trace", cost_class: "ZERO_SOLVE" })).toBe(false);
    expect(runsAsJob({ name: "export.usd_3d", cost_class: "ZERO_SOLVE" })).toBe(false);
  });
});

describe("describeAccelerator", () => {
  const accel = (over: Partial<NonNullable<Doctor["accelerator"]>>): Doctor => ({
    checks: [],
    all_ok: true,
    cuda_available: true,
    accelerator: {
      backend: "cuda",
      torch_build: "cuda",
      device_available: true,
      device_name: "NVIDIA L4",
      hip_version: null,
      cuda_version: "12.8",
      ...over,
    },
  });

  it("tells AMD from NVIDIA", () => {
    expect(describeAccelerator(accel({}))).toMatch(/NVIDIA CUDA \(NVIDIA L4\)/);
    expect(
      describeAccelerator(accel({ backend: "rocm", torch_build: "rocm", device_name: "AMD Instinct MI300X" })),
    ).toMatch(/AMD ROCm \(AMD Instinct MI300X\)/);
  });

  it("separates a CPU-only build from a GPU build that finds no device", () => {
    expect(describeAccelerator(accel({ backend: "none", torch_build: "cpu", device_name: null }))).toMatch(
      /CPU only/,
    );
    expect(describeAccelerator(accel({ backend: "none", torch_build: "rocm", device_name: null }))).toMatch(
      /AMD ROCm build.*check its driver/,
    );
  });

  it("falls back to the old wording for a server without device reporting", () => {
    expect(describeAccelerator({ cuda_available: true })).toBe(" GPU detected.");
    expect(describeAccelerator({ cuda_available: false })).toBe(" No GPU: CPU paths are used.");
    expect(describeAccelerator({ cuda_available: null })).toBe("");
  });
});

describe("ExportCard", () => {
  const envelope = {
    ok: true,
    capability: "export.usd_3d",
    dry_run: false,
    result: { output_path: "exports/part.usda", file_sha256: "cd".repeat(32) },
    error_code: null,
    error_message: null,
    recovery_hint: null,
    allowed_next_actions: [],
    artifact_paths: ["exports/part.usda"],
    receipt_sha256: "cd".repeat(32),
    wall_time_s: 0.1,
    budget: {},
  };

  it("exports OpenUSD through its own capability and strips a typed extension", async () => {
    const calls: { url: string; body: { arguments: Record<string, unknown> } }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (init?.method === "POST") calls.push({ url, body: JSON.parse(String(init.body)) });
        return json(envelope);
      }),
    );
    wrap(<ExportCard />);
    await userEvent.click(screen.getByRole("radio", { name: /OpenUSD/ }));
    await userEvent.clear(screen.getByLabelText("File name"));
    await userEvent.type(screen.getByLabelText("File name"), "part.usda");
    expect(screen.getByText(/Writes to exports\/part\.usda in the project/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Export" }));
    await vi.waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]?.url).toMatch(/export\.usd_3d/);
    expect(calls[0]?.body.arguments).toEqual({ workspace_dir: "study_3d", output_path: "exports/part.usda" });
  });

  it("keeps sending the format for the two older exports", async () => {
    const calls: { url: string; body: { arguments: Record<string, unknown> } }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        if (init?.method === "POST") calls.push({ url, body: JSON.parse(String(init.body)) });
        return json({ ...envelope, capability: "export.vtu_or_glb_3d" });
      }),
    );
    wrap(<ExportCard />);
    await userEvent.click(screen.getByRole("radio", { name: /glTF/ }));
    await userEvent.click(screen.getByRole("button", { name: "Export" }));
    await vi.waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]?.url).toMatch(/export\.vtu_or_glb_3d/);
    expect(calls[0]?.body.arguments).toEqual({
      workspace_dir: "study_3d",
      output_path: "exports/result.glb",
      format: "glb",
    });
  });
});
