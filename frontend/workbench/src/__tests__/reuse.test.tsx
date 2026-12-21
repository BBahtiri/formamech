import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ReuseGate, mergeMeasured } from "../components/ReuseGate";
import type { Measurements, ReuseCurves } from "../api/types";

const MEASURED: Measurements = {
  fem_seconds: { value: 42.5, runs: 3, capability: "fem.solve_3d_solid" },
  retrain_seconds: null,
  lora_adapt_seconds: null,
  inference_seconds: { value: 0.004, runs: 9, capability: "surrogate.predict" },
};

const CURVES: ReuseCurves = {
  queries: [1, 10, 100, 1000],
  series: {
    fem_only: [42, 420, 4200, 42000],
    retrain: [3600, 3600, 3640, 4000],
    test_time_lora: [300, 300, 300, 304],
  },
  winner: ["test_time_lora", "test_time_lora", "retrain", "retrain"],
  decision: {
    option: "retrain",
    reason: "retrain is cheapest for 500 expected queries",
    expected_queries: 500,
    option_seconds: { fem_only: 21000, retrain: 3800, test_time_lora: 302 },
    break_even_queries: { retrain: 90, test_time_lora: null },
  },
};

function mockFetch() {
  return vi.fn(async (url: string, init?: RequestInit) => {
    const body = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
    if (url.endsWith("/project/measurements")) return body(MEASURED);
    if (url.endsWith("/reuse/curves")) return body(CURVES);
    if (url.includes("/capabilities/governance.decide_reuse/invoke")) {
      return body({
        ok: true,
        capability: "governance.decide_reuse",
        dry_run: false,
        result: {},
        error_code: null,
        error_message: null,
        recovery_hint: null,
        allowed_next_actions: [],
        artifact_paths: [],
        receipt_sha256: "ab".repeat(32),
        wall_time_s: 0.01,
        budget: {},
      });
    }
    throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
  });
}

afterEach(() => vi.unstubAllGlobals());

describe("mergeMeasured", () => {
  it("overlays only measured roles", () => {
    const merged = mergeMeasured(
      {
        fem_seconds: 120,
        inference_seconds: 0.02,
        lora_adapt_seconds: 300,
        retrain_seconds: 3600,
        recalibration_cases: 0,
        lora_rollback_probability: 0,
        fem_fallback_rate: 0,
      },
      MEASURED,
    );
    expect(merged.fem_seconds).toBe(42.5);
    expect(merged.inference_seconds).toBe(0.004);
    expect(merged.retrain_seconds).toBe(3600);
  });
});

describe("ReuseGate", () => {
  it("prefills measured timings, draws the curves and records a decision", async () => {
    const fetchMock = mockFetch();
    vi.stubGlobal("fetch", fetchMock);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <ReuseGate />
      </QueryClientProvider>,
    );

    const fem = await screen.findByLabelText("One FEM solve (s)");
    await waitFor(() => expect((fem as HTMLInputElement).value).toBe("42.5"));
    expect(await screen.findByText(/measured: median of 3 runs/)).toBeInTheDocument();
    expect(await screen.findByRole("img", { name: /Total cost of each option/ })).toBeInTheDocument();
    expect(await screen.findByText(/cheapest option is/)).toBeInTheDocument();
    expect(screen.getByText("Retrain surrogate", { selector: ".badge" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Record this decision" }));
    expect(await screen.findByText("recorded")).toBeInTheDocument();
    const call = fetchMock.mock.calls.find(([u]) => String(u).includes("governance.decide_reuse/invoke"));
    expect(call).toBeDefined();
    const sent = JSON.parse(String((call?.[1] as RequestInit).body)) as {
      arguments: { costs: { fem_seconds: number }; revision: string };
    };
    expect(sent.arguments.costs.fem_seconds).toBe(42.5);
    expect(sent.arguments.revision).toBe("parameter_shift");
  });

  it("sends the share of predictions sent back to FEM as a fraction", async () => {
    const fetchMock = mockFetch();
    vi.stubGlobal("fetch", fetchMock);
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <ReuseGate />
      </QueryClientProvider>,
    );
    const rate = await screen.findByLabelText("Sent back to FEM (%)");
    await userEvent.clear(rate);
    await userEvent.type(rate, "25");
    await userEvent.click(screen.getByRole("button", { name: "Record this decision" }));
    expect(await screen.findByText("recorded")).toBeInTheDocument();
    const call = fetchMock.mock.calls.find(([u]) => String(u).includes("governance.decide_reuse/invoke"));
    const sent = JSON.parse(String((call?.[1] as RequestInit).body)) as {
      arguments: { costs: { fem_fallback_rate: number } };
    };
    expect(sent.arguments.costs.fem_fallback_rate).toBeCloseTo(0.25, 12);
  });

  it("marks an edited field as user-provided", async () => {
    vi.stubGlobal("fetch", mockFetch());
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <ReuseGate />
      </QueryClientProvider>,
    );
    const fem = await screen.findByLabelText("One FEM solve (s)");
    await waitFor(() => expect((fem as HTMLInputElement).value).toBe("42.5"));
    await userEvent.clear(fem);
    await userEvent.type(fem, "7");
    expect(screen.queryByText(/measured: median of 3 runs/)).not.toBeInTheDocument();
  });
});
