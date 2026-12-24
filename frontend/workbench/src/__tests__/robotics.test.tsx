import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SafetyExplorer, safetyArguments } from "../components/SafetyExplorer";
import { SOFT_ROBOT_PHYSICS, SoftRobotCards } from "../components/SoftRobotCards";
import { SolveSummary } from "../components/AnalysisResult";
import { AnalysisPage } from "../pages/AnalysisPage";
import { type ClosedLoop, parseNumber, summarize, timeAxis } from "../lib/robotics";
import type { CapabilityDoc, Envelope } from "../api/types";

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

const FIELDS = {
  state0: "0.2",
  state1: "0.5",
  uNominal: "3",
  low: "0.8",
  high: "1.2",
  truth: "1.0",
  steps: "60",
};

const loop = (over: Partial<ClosedLoop> = {}): ClosedLoop => ({
  scenario: "block_wall",
  dt_s: 0.05,
  wall: 1,
  limit: 1,
  position: [0.2, 0.6, 0.99],
  velocity: [0.5, 0.4, 0],
  u_applied: [3, 3, 0.2],
  u_nominal: [3, 3, 3],
  modified: [false, false, true],
  rollout_margin: [0.7, 0.3, 0.01],
  violated: false,
  max_position: 0.99,
  ...over,
});

const envelope = (result: Record<string, unknown> | null, over: Partial<Envelope> = {}): Envelope => ({
  ok: true,
  capability: "control.filter_rollout_cbf",
  dry_run: false,
  result,
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: "ab".repeat(32),
  wall_time_s: 0.2,
  budget: {},
  ...over,
});

function wrap(node: React.ReactNode, path = "/") {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}>{node}</MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("robotics helpers", () => {
  it("builds a time axis from the step size", () => {
    expect(timeAxis(loop())).toEqual([0, 0.05, 0.1]);
  });

  it("summarises a run: steps the filter changed, overshoot, worst margin", () => {
    expect(summarize(loop())).toEqual({ steps: 3, modifiedSteps: 1, exceededBy: 0, minMargin: 0.01 });
    const bad = summarize(loop({ violated: true, max_position: 1.25, rollout_margin: [null, null, null] }));
    expect(bad.exceededBy).toBeCloseTo(0.25);
    expect(bad.minMargin).toBeNull(); // the unfiltered run has no margin to report
  });

  it("reads numbers strictly", () => {
    expect(parseNumber(" 1.5 ")).toBe(1.5);
    expect(parseNumber("")).toBeNull();
    expect(parseNumber("abc")).toBeNull();
    expect(parseNumber("Infinity")).toBeNull();
  });
});

describe("safetyArguments", () => {
  it("builds the capability call, always asking for the unfiltered run to compare with", () => {
    const { args, problem } = safetyArguments("stick_slip_wall", FIELDS);
    expect(problem).toBeNull();
    expect(args).toEqual({
      scenario: "stick_slip_wall",
      state: [0.2, 0.5],
      u_nominal: 3,
      uncertainty_range: [0.8, 1.2],
      true_uncertainty: 1,
      simulate_steps: 60,
      compare_unfiltered: true,
    });
  });

  it("names the first thing wrong", () => {
    expect(safetyArguments("block_wall", { ...FIELDS, steps: "x" }).problem).toMatch(/Steps needs a number/);
    expect(safetyArguments("block_wall", { ...FIELDS, low: "2" }).problem).toMatch(/low end/);
    expect(safetyArguments("block_wall", { ...FIELDS, steps: "500" }).problem).toMatch(/between 1 and 400/);
  });
});

describe("SafetyExplorer", () => {
  it("shows the filter holding a limit that the unfiltered run crosses", async () => {
    const sent: { body?: unknown } = {};
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        sent.body = JSON.parse(String(init?.body));
        return json(
          envelope({
            decision: { state: "NOMINAL", modified: false, reason: "nominal control keeps margin", u_nominal: [3], u_safe: [3], min_barrier: 0.7 },
            closed_loop: loop(),
            closed_loop_unfiltered: loop({ violated: true, max_position: 1.4, modified: [false, false, false], rollout_margin: [null, null, null] }),
          }),
        );
      }),
    );
    wrap(<SafetyExplorer />);
    await userEvent.click(screen.getByRole("button", { name: "Run with and without the filter" }));
    expect(await screen.findByText(/exceeds the limit by 0\.4/)).toBeInTheDocument();
    expect(screen.getByText("stays inside the limit")).toBeInTheDocument();
    expect(screen.getByText("1 of 3 steps")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Position over time/ })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Command over time/ })).toBeInTheDocument();
    expect(screen.getByText(/not a safety case for a real robot/)).toBeInTheDocument();
    expect(sent.body).toMatchObject({ arguments: { scenario: "block_wall", compare_unfiltered: true, simulate_steps: 60 } });
  });

  it("reports a bad form without calling the server", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    wrap(<SafetyExplorer />);
    await userEvent.clear(screen.getByLabelText("Steps"));
    await userEvent.type(screen.getByLabelText("Steps"), "0");
    await userEvent.click(screen.getByRole("button", { name: "Run with and without the filter" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("between 1 and 400");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("relabels the uncertain quantity when the scenario changes", async () => {
    wrap(<SafetyExplorer />);
    expect(screen.getByText("Actual mass")).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Scenario"), "stick_slip_wall");
    expect(screen.getByText("Actual friction coefficient")).toBeInTheDocument();
  });

  it("shows a refusal from the capability instead of a chart", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        json(envelope(null, { ok: false, error_code: "INVALID_ARGUMENTS", error_message: "bad range", recovery_hint: "fix it" })),
      ),
    );
    wrap(<SafetyExplorer />);
    await userEvent.click(screen.getByRole("button", { name: "Run with and without the filter" }));
    expect(await screen.findByText("bad range", { exact: false })).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });
});

describe("SoftRobotCards", () => {
  it("links each soft-robot physics to the Analysis page ready on it", () => {
    wrap(<SoftRobotCards />);
    const links = screen.getAllByRole("link", { name: "Open in Analysis" });
    expect(links).toHaveLength(SOFT_ROBOT_PHYSICS.length);
    expect(links[0]).toHaveAttribute("href", `/p/analysis?physics=${encodeURIComponent(SOFT_ROBOT_PHYSICS[0].capability)}`);
    // The others also run on the user's part. These cards describe the soft-robot test piece.
    expect(links[1]).toHaveAttribute("href", `/p/analysis?physics=${encodeURIComponent(SOFT_ROBOT_PHYSICS[1].capability)}&on=test-piece`);
  });
});

describe("SolveSummary", () => {
  it("shows the headline numbers of a converged solve", () => {
    wrap(
      <SolveSummary
        env={envelope({
          converged: true,
          tip_position_mm: [1.5, 0, 42.25],
          max_fbg_microstrain: 161.86,
          iterations: 4,
          unrelated: "x",
        })}
      />,
    );
    // The result card states the outcome once; the summary only carries the numbers.
    expect(screen.getByText("1.5, 0, 42.25")).toBeInTheDocument();
    expect(screen.getByText("Peak fibre strain (µε)")).toBeInTheDocument();
    expect(screen.getByText("Iterations")).toBeInTheDocument();
  });

  it("says nothing for a solve that did not converge or has no convergence flag", () => {
    wrap(<SolveSummary env={envelope({ converged: false, max_displacement_mm: 0 })} />);
    wrap(<SolveSummary env={envelope({ max_displacement_mm: 3 })} />);
    expect(screen.queryByText("converged")).not.toBeInTheDocument();
  });
});

describe("AnalysisPage deep link", () => {
  const CAP = (name: string) => ({
    name,
    domain: "surrogate",
    summary: `${name} summary`,
    cost_class: "SOLVER_ORACLE",
    default_fem_solves: 1,
    tags: [],
    page: "analysis",
  });

  it("opens the physics named in the link, with a preset that converges", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/api/v1/capabilities")) {
          return json([CAP("fem.solve_3d_solid"), CAP("fem.solve_follower_pressure_3d")]);
        }
        if (url.endsWith("/capabilities/fem.solve_follower_pressure_3d")) {
          return json({
            ...CAP("fem.solve_follower_pressure_3d"),
            description: "",
            epistemic_scope: "scope",
            idempotent: false,
            version: "1",
            input_schema: { type: "object", properties: { pressure_mpa: { type: "number" }, load_steps: { type: "integer" } } },
          });
        }
        if (url.endsWith("/api/v1/project")) return json({ previews: [], results: [] });
        throw new Error(`unexpected ${url}`);
      }),
    );
    wrap(<AnalysisPage />, "/p/analysis?physics=fem.solve_follower_pressure_3d");
    expect(await screen.findByRole("heading", { name: "Follower pressure" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByLabelText("Analysis type")).toHaveValue("fem.solve_follower_pressure_3d"));
    // The pneumatic solve does not converge at its schema defaults, so the form starts from values that do.
    expect(await screen.findByDisplayValue("0.02")).toBeInTheDocument();
    expect(screen.getByDisplayValue("4")).toBeInTheDocument();
  });
});

describe("CapabilityRunner lists", () => {
  const cap = (required: string[]): CapabilityDoc => ({
    name: "fem.solve_tendon_continuum_3d",
    domain: "fem",
    summary: "s",
    cost_class: "ZERO_SOLVE",
    default_fem_solves: 0,
    tags: [],
    page: "analysis",
    description: "",
    epistemic_scope: "",
    idempotent: true,
    version: "1",
    input_schema: {
      type: "object",
      required,
      properties: {
        tensions: { type: "array", minItems: 4, maxItems: 4, items: { type: "number" } },
      },
    },
  });

  it("does not fill an optional list with blank rows that could never validate", async () => {
    const sent: { body?: unknown } = {};
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        sent.body = JSON.parse(String(init?.body));
        return json(envelope({ ok: 1 }));
      }),
    );
    const { CapabilityRunner } = await import("../components/CapabilityRunner");
    wrap(<CapabilityRunner cap={cap([])} />);
    await userEvent.click(screen.getByRole("button", { name: "Run" }));
    await waitFor(() => expect(sent.body).toBeDefined()); // it submitted: the list stayed empty
    expect(sent.body).toMatchObject({ arguments: {}, dry_run: false });
  });

  it("ties each label to the field of its own form when a page has several", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { CapabilityRunner } = await import("../components/CapabilityRunner");
    const steps = { type: "object", properties: { steps: { type: "number", title: "Steps" } } };
    const two = ["control.humanoid_walk", "robotics.part_life"].map((name) => ({ ...cap([]), name, input_schema: steps }));
    wrap(
      <>
        {two.map((c, k) => (
          <CapabilityRunner key={c.name} cap={c} initial={{ steps: k + 1 }} />
        ))}
      </>,
    );
    const labels = screen.getAllByText("Steps", { selector: "label" }) as HTMLLabelElement[];
    expect(labels.map((l) => (l.control as HTMLInputElement).value)).toEqual(["1", "2"]);
  });

  it("still fills a required list so the user sees what to enter", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { CapabilityRunner } = await import("../components/CapabilityRunner");
    wrap(<CapabilityRunner cap={cap(["tensions"])} />);
    await userEvent.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findAllByText("must be number")).toHaveLength(4);
  });

  it("leaves a switch to the material until someone sets it", async () => {
    const sent: Record<string, unknown>[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        sent.push((JSON.parse(String(init?.body)) as { arguments: Record<string, unknown> }).arguments);
        return json(envelope({ ok: 1 }));
      }),
    );
    const { CapabilityRunner } = await import("../components/CapabilityRunner");
    const form: CapabilityDoc = {
      ...cap([]),
      input_schema: {
        type: "object",
        properties: {
          ductile: { type: "boolean", title: "Let it yield" },
          crack_model: { type: "string", title: "Crack", default: "cohesive", "x-only-with": { ductile: [false, null] } },
        },
      },
    };
    wrap(<CapabilityRunner cap={form} />);
    const run = async () => {
      const before = sent.length;
      await userEvent.click(screen.getByRole("button", { name: "Run" }));
      await waitFor(() => expect(sent.length).toBe(before + 1));
      return sent[before];
    };
    const choice = screen.getByLabelText("Let it yield");
    expect(choice).toHaveDisplayValue("By the material");
    expect(await run()).toEqual({ crack_model: "cohesive" });
    await userEvent.selectOptions(choice, "Yes");
    expect(screen.queryByLabelText("Crack")).not.toBeInTheDocument();
    expect(await run()).toEqual({ ductile: true });
    await userEvent.selectOptions(choice, "No");
    expect(await run()).toEqual({ ductile: false, crack_model: "cohesive" });
    await userEvent.selectOptions(choice, "By the material");
    expect(await run()).toEqual({ crack_model: "cohesive" });
  });

  it("takes changes from two places on the page, each once", async () => {
    vi.stubGlobal("fetch", vi.fn());
    const { CapabilityRunner } = await import("../components/CapabilityRunner");
    const form: CapabilityDoc = {
      ...cap([]),
      input_schema: { type: "object", properties: { a: { type: "number", title: "First" }, b: { type: "number", title: "Second" } } },
    };
    const set = (key: string, version: number, value: number) => ({
      version,
      apply: (f: Record<string, unknown>) => ({ ...f, [key]: value }),
    });
    const client = new QueryClient();
    const at = (patches: (ReturnType<typeof set> | null)[]) => (
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <CapabilityRunner cap={form} initial={{ a: 1, b: 2 }} patches={patches} />
        </MemoryRouter>
      </QueryClientProvider>
    );
    const { rerender } = render(at([set("a", 1, 10), null]));
    const field = (name: string) => screen.getByLabelText(name) as HTMLInputElement;
    expect([field("First").value, field("Second").value]).toEqual(["10", "2"]);
    await userEvent.clear(field("First"));
    await userEvent.type(field("First"), "7");
    // The second source changes: the user's own value of the first stays.
    rerender(at([set("a", 1, 10), set("b", 1, 20)]));
    expect([field("First").value, field("Second").value]).toEqual(["7", "20"]);
  });
});
