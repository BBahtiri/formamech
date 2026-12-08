import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CapabilityTool } from "../components/CapabilityTool";

const CAP = {
  name: "validate.demo",
  domain: "validate",
  summary: "demo",
  description: "demo",
  cost_class: "ZERO_SOLVE",
  tags: [],
  default_fem_solves: 0,
  epistemic_scope: "numerical agreement only",
  idempotent: true,
  version: "1",
  input_schema: {
    type: "object",
    properties: { dataset_json: { type: "string", title: "dataset_json" } },
    required: ["dataset_json"],
  },
};

const ENVELOPE = {
  ok: true,
  capability: "validate.demo",
  dry_run: false,
  result: { answer: 42 },
  error_code: null,
  error_message: null,
  recovery_hint: null,
  allowed_next_actions: [],
  artifact_paths: [],
  receipt_sha256: "ab".repeat(32),
  wall_time_s: 0.01,
  budget: {},
};

function mockApi() {
  const invoked: unknown[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const json = (data: unknown) =>
        new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
      if (url.endsWith("/capabilities/validate.demo")) return json(CAP);
      if (url.includes("/examples/")) return json({ _note: "SYNTHETIC EXAMPLE" });
      if (url.includes("/project/uploads/")) return json({ path: "uploads/example_tests.json", bytes: 10, sha256: "x" });
      if (url.includes("/project/files")) return json([]);
      if (url.endsWith("/capabilities/validate.demo/invoke")) {
        invoked.push(JSON.parse(String(init?.body)));
        return json(ENVELOPE);
      }
      throw new Error(`unexpected ${init?.method ?? "GET"} ${url}`);
    }),
  );
  return invoked;
}

const renderTool = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter>
        <CapabilityTool
          capability="validate.demo"
          title="Demo tool"
          intro="Intro"
          example={{ kind: "component_tests", field: "dataset_json" }}
          view={(r) => <p>result {JSON.stringify(r)}</p>}
        />
      </MemoryRouter>
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe("results computed from the example file", () => {
  it("say so, so an invented tier is never mistaken for evidence", async () => {
    const user = userEvent.setup();
    mockApi();
    renderTool();
    await user.click(await screen.findByRole("button", { name: "Load an example file" }));
    await waitFor(() => expect(screen.getByDisplayValue("uploads/example_tests.json")).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByText(/result \{"answer":42\}/)).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("synthetic example file, not from measurements");
  });

  it("stay quiet when the run used the user's own file", async () => {
    const user = userEvent.setup();
    mockApi();
    renderTool();
    await user.click(await screen.findByRole("button", { name: "Load an example file" }));
    const field = await screen.findByDisplayValue("uploads/example_tests.json");
    await user.clear(field);
    await user.type(field, "uploads/my_tests.json");
    await user.click(screen.getByRole("button", { name: "Run" }));
    expect(await screen.findByText(/result \{"answer":42\}/)).toBeInTheDocument();
    expect(screen.queryByRole("status")).toBeNull();
  });
});
