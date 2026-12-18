import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { EdgeRuntimeView } from "../components/EdgeRuntimeExport";
import { type EdgeRuntime, cApi, isEdgeRuntime } from "../lib/edgeRuntime";
import { capabilityLabel } from "../lib/labels";
import { runsAsJob } from "../lib/run";
// A real output of export.c99_edge_runtime on a small trained bundle
// (tests/harness/test_edge_export_capability.py keeps its fields current).
import fixture from "./edgeRuntime.fixture.json";

const result = fixture as unknown as EdgeRuntime;

const wrap = (node: React.ReactNode) =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>{node}</MemoryRouter>
    </QueryClientProvider>,
  );

describe("C99 edge runtime export", () => {
  it("recognises the result, names the capability and runs it as a job", () => {
    expect(isEdgeRuntime(result)).toBe(true);
    expect(isEdgeRuntime({ schema: "other" })).toBe(false);
    expect(capabilityLabel("export.c99_edge_runtime")).toBe("Put the surrogate on a controller (C99)");
    expect(runsAsJob({ name: "export.c99_edge_runtime", cost_class: "SURROGATE" })).toBe(true);
    expect(cApi("plate")[0]).toBe("plate_eval(x, y, y_upper, &ood)");
  });

  it("shows measured latency in µs, memory and that the C matches", () => {
    wrap(<EdgeRuntimeView result={result} />);
    expect(screen.getByRole("heading", { name: "plate on a controller" })).toBeInTheDocument();
    expect(screen.getByText("One evaluation")).toBeInTheDocument();
    expect(screen.getAllByText(/µs/).length).toBeGreaterThan(0);
    expect(screen.getByText("1064 bytes")).toBeInTheDocument();
    expect(screen.getByText("C matches")).toBeInTheDocument();
    expect(screen.getByText(/Timed on the machine that ran the export/)).toHaveTextContent("not on your controller");
  });

  it("gives every margin its unit and marks the guarded output", () => {
    wrap(<EdgeRuntimeView result={result} />);
    const table = screen.getByRole("table", { name: "Outputs and their margins" });
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(1 + result.distillation.margin.length);
    expect(within(rows[1] as HTMLElement).getByText(/guarded/)).toBeInTheDocument();
    expect(within(rows[1] as HTMLElement).getAllByText(/MPa/).length).toBe(2);
    expect(within(rows[2] as HTMLElement).getAllByText(/mm/).length).toBe(2);
  });

  it("says what the surrogate refused and what the C still admits, and carries the claim and scope", () => {
    wrap(<EdgeRuntimeView result={result} />);
    expect(screen.getByText("Before you deploy")).toBeInTheDocument();
    expect(screen.getByText(/the C answers there where the surrogate would not/)).toBeInTheDocument();
    expect(screen.getByText(new RegExp(`${result.guard.refused_admitted_by_guard} of those fall inside`))).toBeInTheDocument();
    expect(screen.getByText("not verified")).toBeInTheDocument();
    expect(screen.getByText(/Numerical verification, not experimental validation/)).toBeInTheDocument();
    expect(screen.getByText(/an estimate from the FLOP count, not a measurement/)).toBeInTheDocument();
  });

  it("raises an alert when the compiled C does not match", () => {
    const bad: EdgeRuntime = {
      ...result,
      parity: { ...result.parity, passed: false },
      warnings: ["the compiled C did not match the PyTorch head; do not deploy it"],
    };
    wrap(<EdgeRuntimeView result={bad} />);
    expect(screen.getByRole("alert")).toHaveTextContent("do not deploy it");
    expect(screen.getByText("C does not match")).toBeInTheDocument();
  });
});
