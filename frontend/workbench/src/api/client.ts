import { ENDPOINTS, fill } from "./endpoints";
import type {
  CapabilityDoc,
  CapabilitySummary,
  Doctor,
  Envelope,
  FieldSet,
  Job,
  LedgerPage,
  LedgerVerify,
  Lineage,
  Measurements,
  PageInfo,
  PlanCheck,
  Project,
  ProjectFile,
  ReferenceSolverList,
  ReuseCosts,
  ReuseCurves,
  RobotStatus,
  RunDetail,
  RunList,
  SessionInfo,
} from "./types";

const TOKEN_KEY = "formamech-workbench-token";

/**
 * The server prints a URL like http://localhost:8765/#token=... The token stays
 * in the URL fragment (never sent to the server), is moved into sessionStorage
 * and removed from the address bar.
 */
export function captureToken(): string | null {
  const match = /[#&]token=([^&]+)/.exec(window.location.hash);
  if (match?.[1]) {
    sessionStorage.setItem(TOKEN_KEY, decodeURIComponent(match[1]));
    history.replaceState(null, "", window.location.pathname + window.location.search);
  }
  return sessionStorage.getItem(TOKEN_KEY);
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly body?: unknown,
  ) {
    super(message);
  }
}

function headers(extra?: Record<string, string>): Record<string, string> {
  const token = sessionStorage.getItem(TOKEN_KEY);
  return { ...(token ? { Authorization: `Bearer ${token}` } : {}), ...extra };
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: headers(body === undefined ? undefined : { "Content-Type": "application/json" }),
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = text;
  }
  if (!res.ok) {
    const detail = (parsed as { detail?: { error?: string; message?: string } } | null)?.detail;
    throw new ApiError(
      res.status,
      detail?.error ?? `http_${res.status}`,
      detail?.message ?? res.statusText,
      parsed,
    );
  }
  return parsed as T;
}

export const api = {
  pages: () => request<PageInfo[]>("GET", ENDPOINTS.pages),
  capabilities: () => request<CapabilitySummary[]>("GET", ENDPOINTS.capabilities),
  capability: (name: string) =>
    request<CapabilityDoc>("GET", fill(ENDPOINTS.capability, { name })),
  /** Synchronous run. A refusal (HTTP 422) still carries a full envelope. */
  async invoke(name: string, args: Record<string, unknown>, dryRun: boolean): Promise<Envelope> {
    try {
      return await request<Envelope>("POST", fill(ENDPOINTS.invoke, { name }), {
        arguments: args,
        dry_run: dryRun,
      });
    } catch (err) {
      if (err instanceof ApiError && err.status === 422 && err.body && typeof err.body === "object") {
        return err.body as Envelope;
      }
      throw err;
    }
  },
  submitJob: (capability: string, args: Record<string, unknown>, dryRun: boolean) =>
    request<Job>("POST", ENDPOINTS.jobs, { capability, arguments: args, dry_run: dryRun }),
  jobs: () => request<Job[]>("GET", ENDPOINTS.jobs),
  job: (id: string) => request<Job>("GET", fill(ENDPOINTS.job, { job_id: id })),
  cancelJob: (id: string) => request<Job>("POST", fill(ENDPOINTS.jobCancel, { job_id: id })),
  /** Make sure so many FEM solves, and so much time, are left for this project. The ledger records it. */
  allowSolves: (count: number, seconds?: number) =>
    request<{ granted: boolean }>("POST", ENDPOINTS.sessionBudget, { fem_solves: count, ...(seconds ? { seconds } : {}) }),
  project: () => request<Project>("GET", ENDPOINTS.project),
  doctor: () => request<Doctor>("GET", ENDPOINTS.doctor),
  referenceSolvers: () => request<ReferenceSolverList>("GET", ENDPOINTS.referenceSolvers),
  /** Check a plan of capability calls against the project; read-only, nothing runs or is ledgered. */
  checkPlan: (steps: { capability: string; arguments?: Record<string, unknown> }[]) =>
    request<PlanCheck>("POST", ENDPOINTS.planCheck, { steps }),
  /** Where the project's robot stands (`robotics.robot_status`); read-only, not ledgered. */
  robotStatus: () => request<RobotStatus>("GET", ENDPOINTS.robotStatus),
  files: (suffixes: string[] = []) =>
    request<ProjectFile[]>(
      "GET",
      `${ENDPOINTS.files}${suffixes.length ? `?suffix=${encodeURIComponent(suffixes.join(","))}` : ""}`,
    ),
  ledger: (limit = 200) => request<LedgerPage>("GET", `${ENDPOINTS.ledger}?limit=${limit}&tail=true`),
  verifyLedger: () => request<LedgerVerify>("POST", ENDPOINTS.ledgerVerify),
  /** Where each project file came from, from the session, serving and sign-off ledgers; read-only. */
  lineage: () => request<Lineage>("GET", ENDPOINTS.ledgerLineage),
  /** Successful runs of the project from every client, newest first. */
  runs: (limit = 200) => request<RunList>("GET", `${ENDPOINTS.runs}?limit=${limit}`),
  run: (entrySha256: string) =>
    request<RunDetail>("GET", fill(ENDPOINTS.run, { entry_sha256: entrySha256 })),
  sha256: (path: string) =>
    request<{ path: string; sha256: string; bytes: number }>(
      "GET",
      `${ENDPOINTS.sha256}?path=${encodeURIComponent(path)}`,
    ),
  session: () => request<SessionInfo>("GET", ENDPOINTS.session),
  measurements: () => request<Measurements>("GET", ENDPOINTS.measurements),
  fields: (path: string) =>
    request<FieldSet>("GET", `${ENDPOINTS.fields}?path=${encodeURIComponent(path)}`),
  /** A small synthetic input file for a Validate tool, to show its layout. */
  validationExample: (kind: string) =>
    request<Record<string, unknown>>("GET", fill(ENDPOINTS.validationExample, { kind })),
  reuseCurves: (costs: ReuseCosts, revision: string, expectedQueries: number) =>
    request<ReuseCurves>("POST", ENDPOINTS.reuseCurves, {
      costs,
      revision,
      expected_queries: expectedQueries,
    }),
  /** Reads a JSON artifact (such as a mesh preview) through the authenticated route. */
  async artifactJson<T>(path: string): Promise<T> {
    return request<T>("GET", api.artifactUrl(path));
  },
  /** Uploads a file into the project and returns its project-relative path. */
  async upload(file: File): Promise<{ path: string; bytes: number; sha256: string }> {
    const res = await fetch(ENDPOINTS.uploads.replace("{filename}", encodeURIComponent(file.name)), {
      method: "PUT",
      headers: headers(),
      body: file,
    });
    const body: unknown = await res.json().catch(() => null);
    if (!res.ok) {
      const d = (body as { detail?: { error?: string; message?: string } } | null)?.detail;
      throw new ApiError(res.status, d?.error ?? `http_${res.status}`, d?.message ?? res.statusText);
    }
    return body as { path: string; bytes: number; sha256: string };
  },
  artifactUrl: (path: string) =>
    ENDPOINTS.artifact.replace("{path}", path.split("/").map(encodeURIComponent).join("/")),
  /** Authenticated download (plain links cannot send the session token). */
  async downloadArtifact(path: string): Promise<void> {
    const res = await fetch(api.artifactUrl(path), { headers: headers() });
    if (!res.ok) throw new ApiError(res.status, `http_${res.status}`, res.statusText);
    const url = URL.createObjectURL(await res.blob());
    const a = document.createElement("a");
    a.href = url;
    a.download = path.split("/").pop() ?? "artifact";
    a.click();
    URL.revokeObjectURL(url);
  },
};

/** Opens the job event stream. EventSource cannot send headers, so use fetch. */
export async function streamJob(
  id: string,
  onState: (job: Job) => void,
  onLog: (text: string) => void,
  signal: AbortSignal,
): Promise<void> {
  const res = await fetch(fill(ENDPOINTS.jobEvents, { job_id: id }), {
    headers: headers(),
    signal,
  });
  if (!res.ok || !res.body) return;
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    let idx = buffer.indexOf("\n\n");
    while (idx >= 0) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const event = /^event: (.+)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (event === "state" && data) onState(JSON.parse(data) as Job);
      if (event === "log" && data) onLog(JSON.parse(data) as string);
      if (event === "done") return;
      idx = buffer.indexOf("\n\n");
    }
  }
}
