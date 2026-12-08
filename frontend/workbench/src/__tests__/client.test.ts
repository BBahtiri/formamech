import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, captureToken } from "../api/client";
import { ENDPOINTS, fill } from "../api/endpoints";

beforeEach(() => {
  sessionStorage.clear();
  window.location.hash = "";
});
afterEach(() => vi.restoreAllMocks());

describe("session token", () => {
  it("moves the token from the URL fragment into sessionStorage and removes it", () => {
    window.location.hash = "#token=abc123";
    expect(captureToken()).toBe("abc123");
    expect(window.location.hash).toBe("");
    expect(sessionStorage.getItem("formamech-workbench-token")).toBe("abc123");
  });

  it("sends the token as a bearer header", async () => {
    sessionStorage.setItem("formamech-workbench-token", "tok");
    const fetchMock = vi.fn().mockResolvedValue(new Response("[]", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await api.pages();
    const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer tok");
  });
});

describe("invoke", () => {
  it("returns the envelope of a refusal (HTTP 422) instead of throwing", async () => {
    const envelope = { ok: false, error_code: "INVALID_ARGUMENTS", capability: "x" };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(envelope), { status: 422 })));
    expect((await api.invoke("x", {}, false)).error_code).toBe("INVALID_ARGUMENTS");
  });

  it("raises ApiError with the server's code for other failures", async () => {
    const body = { detail: { error: "session_busy", message: "job abc owns the session" } };
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async () => new Response(JSON.stringify(body), { status: 409 })),
    );
    await expect(api.invoke("x", {}, false)).rejects.toMatchObject({ status: 409, code: "session_busy" });
    await expect(api.invoke("x", {}, false)).rejects.toBeInstanceOf(ApiError);
  });
});

describe("endpoints", () => {
  it("fills and encodes path parameters", () => {
    expect(fill(ENDPOINTS.invoke, { name: "fem.solve_3d_solid" })).toBe(
      "/api/v1/capabilities/fem.solve_3d_solid/invoke",
    );
    expect(fill(ENDPOINTS.job, { job_id: "a/b" })).toBe("/api/v1/jobs/a%2Fb");
  });
});
