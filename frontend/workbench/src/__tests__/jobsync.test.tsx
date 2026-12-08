import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Job } from "../api/types";
import { useJobCompletionSync } from "../lib/queries";

const job = (id: string, state: Job["state"]): Job => ({
  id,
  capability: "cad.generate_sample_3d",
  dry_run: false,
  state,
  created_at: "2026-01-01T00:00:00Z",
  started_at: null,
  finished_at: null,
  exit_code: null,
  error: null,
  ok: null,
});

function Mount() {
  useJobCompletionSync();
  return null;
}

function setup(lists: Job[][]) {
  let i = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      const body = lists[Math.min(i++, lists.length - 1)];
      return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    }),
  );
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const spy = vi.spyOn(qc, "invalidateQueries");
  render(
    <QueryClientProvider client={qc}>
      <Mount />
    </QueryClientProvider>,
  );
  const projectRefreshes = () => spy.mock.calls.filter(([f]) => JSON.stringify(f?.queryKey) === '["project"]').length;
  return { qc, projectRefreshes };
}

afterEach(() => vi.unstubAllGlobals());

describe("job completion sync", () => {
  it("does not refresh for jobs that were already finished when the page opened", async () => {
    const { qc, projectRefreshes } = setup([[job("a", "SUCCEEDED")], [job("a", "SUCCEEDED")]]);
    await waitFor(() => expect(qc.getQueryData(["jobs"])).toBeDefined());
    await qc.refetchQueries({ queryKey: ["jobs"] });
    expect(projectRefreshes()).toBe(0);
  });

  it("refreshes when a running job finishes", async () => {
    const { qc, projectRefreshes } = setup([[job("a", "RUNNING")], [job("a", "SUCCEEDED")]]);
    await waitFor(() => expect(qc.getQueryData(["jobs"])).toBeDefined());
    await qc.refetchQueries({ queryKey: ["jobs"] });
    await waitFor(() => expect(projectRefreshes()).toBe(1));
  });

  it("refreshes for a job that started and finished between two polls", async () => {
    const { qc, projectRefreshes } = setup([[], [job("b", "SUCCEEDED")]]);
    await waitFor(() => expect(qc.getQueryData(["jobs"])).toEqual([]));
    await qc.refetchQueries({ queryKey: ["jobs"] });
    await waitFor(() => expect(projectRefreshes()).toBe(1));
  });
});
