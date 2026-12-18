import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BundleQualification, claimOf } from "../components/BundleQualification";
import { FmuExport } from "../components/FmuExport";
import type { ParametricQualification } from "../api/types";

const HASH = "ab".repeat(32);

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const QUALIFIED: ParametricQualification = {
  schema: "formamech.parametric-3d-qualification-v1",
  bundle_hash: HASH,
  passed: true,
  granted_claim_level: "HOLDOUT_VERIFIED",
  holdout_count: 3,
  ood_probe_count: 2,
  ood_refusal_rate: 1,
  mean_displacement_rel_l2: 0.181,
  max_displacement_rel_l2: 0.23,
  mean_error_limit: 0.25,
  reason: "passed",
};

const CAP = {
  name: "surrogate.qualify_parametric_3d",
  domain: "surrogate",
  summary: "Qualify",
  description: "",
  cost_class: "SOLVER_ORACLE",
  default_fem_solves: 3,
  tags: [],
  page: "surrogate",
  epistemic_scope: "",
  idempotent: false,
  version: "1",
  input_schema: { type: "object", properties: {} },
};

const MANIFEST = {
  schema: "formamech.parametric-3d-bundle-v1",
  bundle_hash: HASH,
  claim_level: "NOT_VERIFIED",
  train_count: 8,
  training_mode: "x",
  spec: {
    name: "holed-block",
    template_name: "t",
    unit: "mm",
    parameters: [{ name: "lx", lower: 10, upper: 30, initial: 20, unit: "mm" }],
    fixed_constants: {},
  },
  physics: { youngs_modulus_mpa: 15, poisson_ratio: 0.35 },
  ood_detector: { threshold: 3 },
};

function wrap(node: React.ReactNode) {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("claimOf", () => {
  it("grants a claim only to a report that passed", () => {
    expect(claimOf(QUALIFIED)).toBe("HOLDOUT_VERIFIED");
    expect(claimOf({ ...QUALIFIED, passed: false })).toBe("NOT_VERIFIED");
    expect(claimOf(null)).toBe("NOT_VERIFIED");
    expect(claimOf(undefined)).toBe("NOT_VERIFIED");
  });
});

describe("BundleQualification", () => {
  const route = (report: unknown | null, jobs: { body?: unknown } = {}) =>
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/bundle/qualification.json")) {
        return report ? json(report) : json({ detail: "nf" }, 404);
      }
      if (url.endsWith("/capabilities/surrogate.qualify_parametric_3d")) return json(CAP);
      if (url.endsWith("/api/v1/jobs") && init?.method === "POST") {
        jobs.body = JSON.parse(String(init.body));
        return json({ id: "job1", capability: CAP.name, state: "PENDING", dry_run: false });
      }
      if (url.endsWith("/api/v1/jobs")) return json([]);
      if (url.includes("/api/v1/jobs/job1")) {
        return json({ id: "job1", capability: CAP.name, state: "RUNNING", dry_run: false, result: null });
      }
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });

  it("shows the earned claim with its error figure, its limit and the scope", async () => {
    vi.stubGlobal("fetch", route(QUALIFIED));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText("holdout verified")).toBeInTheDocument();
    expect(screen.getByText(/Mean error 18\.1% on 3 unseen designs, limit 25\.0%/)).toBeInTheDocument();
    expect(screen.getByText(/not experimental validation/i)).toBeInTheDocument();
  });

  it("shows the peak stress error and says whether it decided the pass", async () => {
    const stress = {
      qoi_name: "quadrature_peak_von_mises_mpa",
      unit: "MPa",
      sample_count: 3,
      mean_abs_error: 0.05,
      p90_abs_error: 0.08,
      max_abs_error: 0.0912,
      mean_rel_error: 0.071,
      max_rel_error: 0.118,
    };
    const measured = { ...QUALIFIED, physical_unit_errors: { quadrature_peak_von_mises_mpa: stress } };
    vi.stubGlobal("fetch", route(measured));
    const { unmount } = wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    const line = await screen.findByTestId("peak-stress-error");
    expect(line).toHaveTextContent(/mean error 7\.1%, worst 11\.8% \(0\.0912 MPa\) on 3 designs/);
    expect(line).toHaveTextContent(/Measured only/);
    unmount();
    vi.stubGlobal("fetch", route({ ...measured, peak_stress_error_limit: 0.25 }));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByTestId("peak-stress-error")).toHaveTextContent(/Gated: the worst error must stay within 25\.0%/);
  });

  it("does not lend a claim to a bundle the report does not name", async () => {
    vi.stubGlobal("fetch", route({ ...QUALIFIED, bundle_hash: "cd".repeat(32) }));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText(/Not qualified yet/)).toBeInTheDocument();
    expect(screen.queryByText("holdout verified")).not.toBeInTheDocument();
  });

  it("says plainly when a failed qualification earned nothing", async () => {
    vi.stubGlobal(
      "fetch",
      route({ ...QUALIFIED, passed: false, granted_claim_level: "NOT_VERIFIED", mean_displacement_rel_l2: 0.6, reason: "mean_disp_err=0.6000" }),
    );
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    expect(await screen.findByText("not verified")).toBeInTheDocument();
    expect(screen.getByText(/Mean error 60\.0%/)).toBeInTheDocument();
  });

  it("starts the qualification as a job with the chosen holdout count and limit", async () => {
    const jobs: { body?: unknown } = {};
    vi.stubGlobal("fetch", route(null, jobs));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} />);
    await userEvent.click(await screen.findByText("Qualify this surrogate"));
    const holdout = screen.getByLabelText("Unseen designs");
    await userEvent.clear(holdout);
    await userEvent.type(holdout, "5");
    await userEvent.selectOptions(screen.getByLabelText("Error limit"), "0.5");
    await userEvent.selectOptions(screen.getByLabelText("Peak stress limit"), "0.25");
    await userEvent.click(screen.getByRole("button", { name: "Start qualification" }));
    await waitFor(() =>
      expect(jobs.body).toEqual({
        capability: "surrogate.qualify_parametric_3d",
        arguments: {
          bundle_dir: "bundle",
          holdout_count: 5,
          max_mean_displacement_rel_l2: 0.5,
          max_peak_stress_rel_error: 0.25,
        },
        dry_run: false,
      }),
    );
  });

  it("without qualify rights it points to the Surrogate page", async () => {
    vi.stubGlobal("fetch", route(null));
    wrap(<BundleQualification dir="bundle" bundleHash={HASH} allowQualify={false} />);
    expect(await screen.findByRole("link", { name: "Surrogate page" })).toHaveAttribute("href", "/p/surrogate");
    expect(screen.queryByText("Qualify this surrogate")).not.toBeInTheDocument();
  });
});

describe("FmuExport", () => {
  const envelope = (result: Record<string, unknown>) => ({
    ok: true,
    capability: "export.fmu",
    dry_run: false,
    result,
    error_code: null,
    error_message: null,
    recovery_hint: null,
    allowed_next_actions: [],
    artifact_paths: ["exports/lug.fmu"],
    receipt_sha256: "ef".repeat(32),
    wall_time_s: 0.2,
    budget: {},
  });

  const route = (bundles: string[], sent: { body?: unknown } = {}) =>
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith("/capabilities/export.fmu")) return json({ ...CAP, name: "export.fmu", cost_class: "ZERO_SOLVE", input_schema: { type: "object", properties: {} } });
      if (url.endsWith("/api/v1/project")) return json({ bundles });
      if (url.endsWith("/api/v1/session")) {
        return json({ session_id: "s", snapshot: { metadata: { active_parametric_bundle_3d: null } }, budget: {}, busy_job: null });
      }
      if (url.endsWith("/bundle/bundle.json")) return json(MANIFEST);
      if (url.endsWith("/bundle/qualification.json")) return json(QUALIFIED);
      if (url.endsWith("/capabilities/export.fmu/invoke")) {
        sent.body = JSON.parse(String(init?.body));
        return json(
          envelope({
            fmu_path: "exports/lug.fmu",
            fmu_sha256: "aa".repeat(32),
            format: "parametric-3d",
            claim_level: "HOLDOUT_VERIFIED",
            inputs: ["lx"],
            outputs: ["in_envelope", "admissible", "max_displacement_mm"],
          }),
        );
      }
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    });

  it("explains what to do first when there is nothing to export", async () => {
    vi.stubGlobal("fetch", route([]));
    wrap(<FmuExport />);
    expect(await screen.findByText("No trained surrogate to export")).toBeInTheDocument();
  });

  it("exports the surrogate as an embedded-bundle FMU and shows the claim it carries", async () => {
    const sent: { body?: unknown } = {};
    vi.stubGlobal("fetch", route(["bundle"], sent));
    wrap(<FmuExport />);
    const name = await screen.findByLabelText("FMU file name");
    await userEvent.clear(name);
    await userEvent.type(name, "lug");
    expect(await screen.findByText("holdout verified")).toBeInTheDocument(); // read from its qualification
    await userEvent.click(screen.getByRole("button", { name: "Export FMU" }));
    await waitFor(() =>
      expect(sent.body).toEqual({
        arguments: { bundle_path: "bundle", output_path: "exports/lug.fmu" },
        dry_run: false,
      }),
    );
    expect(await screen.findByText("1 inputs, 3 outputs")).toBeInTheDocument();
    expect(screen.getByText(/not a native binary FMU/)).toBeInTheDocument();
  });
});
