import type { ReactNode } from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useLatestResult } from "../lib/stiffness";

const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });
const SHA = "e".repeat(64);

function serve(jobFinished: string | null) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (url.endsWith("/api/v1/jobs")) {
        return json(jobFinished ? [{ id: "j1", capability: "cap.x", state: "SUCCEEDED", dry_run: false, created_at: jobFinished }] : []);
      }
      if (url.includes("/jobs/j1")) {
        return json({ id: "j1", capability: "cap.x", state: "SUCCEEDED", finished_at: jobFinished, result: { ok: true, result: { from: "job" } } });
      }
      if (url.includes(`/runs/${SHA}`)) {
        return json({ entry_sha256: SHA, origin: "agent", client: { kind: "mcp", name: "claude-code" }, timestamp_utc: "2026-12-17T17:00:00Z", result_status: "verified", result: { from: "agent" } });
      }
      if (url.includes("/runs")) {
        return json({ schema: "x", runs: [{ entry_sha256: SHA, capability: "cap.x", origin: "agent", result_available: true, timestamp_utc: "2026-12-17T17:00:00Z" }] });
      }
      throw new Error(url);
    }),
  );
}

const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
);

describe("the latest result of a capability", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("comes from an agent's run when no Workbench job made one", async () => {
    serve(null);
    const { result } = renderHook(() => useLatestResult("cap.x"), { wrapper });
    await waitFor(() => expect(result.current?.result).toEqual({ from: "agent" }));
    expect(result.current?.origin).toBe("agent");
    expect(result.current?.jobId).toBeNull();
  });

  it("is whichever finished last", async () => {
    serve("2026-12-17T18:00:00Z");
    const later = renderHook(() => useLatestResult("cap.x"), { wrapper });
    await waitFor(() => expect(later.result.current?.result).toEqual({ from: "job" }));
    vi.unstubAllGlobals();
    serve("2026-12-17T16:00:00Z");
    const earlier = renderHook(() => useLatestResult("cap.x"), { wrapper });
    await waitFor(() => expect(earlier.result.current?.result).toEqual({ from: "agent" }));
  });
});
