import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CapabilityDoc } from "../api/types";
import { CapabilityRunner } from "../components/CapabilityRunner";
import CapabilityView from "../pages/CapabilityView";
import { ResultView } from "../pages/ResultView";

const DOC = {
  name: "governance.decide_reuse",
  domain: "governance",
  summary: "Decide whether to reuse",
  cost_class: "ZERO_SOLVE",
  default_fem_solves: 0,
  tags: [],
  page: "surrogate",
  description: "",
  epistemic_scope: "Numerical verification only.",
  idempotent: true,
  version: "1.0",
  input_schema: {
    type: "object",
    required: ["expected_queries"],
    properties: { expected_queries: { type: "number", title: "Expected queries" } },
  },
};
const ENVELOPE = {
  ok: true, capability: DOC.name, dry_run: false, result: { cheapest: "retrain" },
  error_code: null, error_message: null, recovery_hint: null, allowed_next_actions: [],
  artifact_paths: [], receipt_sha256: null, wall_time_s: 0.01, budget: {},
};

afterEach(() => vi.restoreAllMocks());

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/c/governance.decide_reuse"]}>
        <Routes>
          <Route path="c/:name" element={<CapabilityView />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("capability page", () => {
  it("builds a form from the schema and sends the typed arguments", async () => {
    const calls: { url: string; body?: string }[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push({ url, body: init?.body as string | undefined });
        const payload = url.endsWith("/invoke") ? ENVELOPE : url.endsWith("/jobs") ? [] : DOC;
        return new Response(JSON.stringify(payload), { status: 200 });
      }),
    );
    renderPage();
    const field = await screen.findByLabelText(/Expected queries/);
    await userEvent.type(field, "500");
    await userEvent.click(screen.getByRole("button", { name: "Run" }));
    await waitFor(() => expect(screen.getByText("completed")).toBeInTheDocument());
    const post = calls.find((c) => c.url.endsWith("/invoke"));
    expect(JSON.parse(post?.body ?? "{}")).toEqual({
      arguments: { expected_queries: 500 },
      dry_run: false,
    });
    expect(screen.getByText("Numerical verification only.")).toBeInTheDocument();
  });

  it("gives each of two forms on a page its own labels", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("[]", { status: 200 })));
    render(
      <QueryClientProvider client={new QueryClient()}>
        <CapabilityRunner cap={DOC as unknown as CapabilityDoc} />
        <CapabilityRunner cap={DOC as unknown as CapabilityDoc} />
      </QueryClientProvider>,
    );
    const [first, second] = screen.getAllByLabelText(/Expected queries/);
    await userEvent.click(screen.getAllByText(/Expected queries/)[1]!);
    expect(second).toHaveFocus();
    expect(first).not.toHaveFocus();
  });

  it("blocks a run with a missing required field and shows the error", async () => {
    const fetchMock = vi.fn(
      async (url: string) => new Response(JSON.stringify(url.endsWith("/jobs") ? [] : DOC), { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    renderPage();
    await userEvent.click(await screen.findByRole("button", { name: "Run" }));
    expect(await screen.findByText(/required/i)).toBeInTheDocument();
    expect(fetchMock.mock.calls.some((c) => String(c[0]).endsWith("/invoke"))).toBe(false);
  });
});

describe("result view", () => {
  it("shows a refusal with its recovery hint", () => {
    render(
      <MemoryRouter>
        <ResultView
          env={{
            ...ENVELOPE, ok: false, error_code: "BREAK_EVEN_NOT_MET",
            error_message: "Exact FEM is cheaper", recovery_hint: "Raise expected_queries.",
            allowed_next_actions: ["fem.solve_3d_solid"],
          }}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText("refused")).toHaveClass("badge-refused");
    expect(screen.getByText("How to fix it")).toBeInTheDocument();
    expect(screen.getByText("Raise expected_queries.")).toBeInTheDocument();
    // A refused run offers its fix, not next steps that assume it worked.
    expect(screen.queryByRole("link", { name: /Static stress/ })).not.toBeInTheDocument();
  });

  it("names next steps in words and opens the page that owns them", () => {
    render(
      <MemoryRouter>
        <ResultView env={{ ...ENVELOPE, allowed_next_actions: ["fem.solve_3d_solid"] }} />
      </MemoryRouter>,
    );
    expect(screen.getByText("completed")).toHaveClass("badge-ok");
    expect(screen.getByRole("link", { name: "Static stress, 3D solid" })).toHaveAttribute(
      "href",
      "/p/analysis?physics=fem.solve_3d_solid",
    );
  });
});
