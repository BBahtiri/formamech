import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import type { CredibilityTableDoc, Envelope, PartCheckDoc } from "../api/types";
import { Button, Spinner, StatusBadge, type Tone } from "../kit";
import { CREDIBILITY_TABLE, SAYS, isAbout, stepHref, tableIn } from "../lib/credibility";
import { LIFE_STATES } from "../lib/partLifeUsed";
import { refreshProjectViews } from "../lib/queries";
import { downloadJson } from "./ReceiptVerify";

const RESULT: Record<string, { label: string; tone: Tone }> = {
  PASS: { label: "passes", tone: "ok" },
  NEAR_MISS: { label: "near miss", tone: "fallback" },
  UNPROVEN: { label: "unproven", tone: "unverified" },
  FAIL: { label: "fails", tone: "refused" },
  REFUSED: { label: "refused", tone: "refused" },
  NOT_CHECKED: { label: "not checked since", tone: "neutral" },
  NOTHING_AGAINST: { label: "holds so far", tone: "ok" },
  CONFIRMED: { label: "confirmed", tone: "certified" },
  BROKEN: { label: "no longer holds", tone: "refused" },
  ...Object.fromEntries(Object.entries(LIFE_STATES).map(([state, says]) => [state.toUpperCase(), says])),
};

const SHORT: Record<string, string> = { part_check: "Part check", other_loads: "Quick answers", life_on_robot: "Life on the robot" };

/** Every factor with what is known about it for each statement, and what to do where something is missing. */
function Factors({ table, reportPath }: { table: CredibilityTableDoc; reportPath: string | undefined }) {
  const { claims, factors } = table;
  return (
    <table className="table factors" aria-label={`Evidence by credibility factor of ${table.standard}`}>
      <thead>
        <tr>
          <th scope="col">Factor</th>
          {claims.map((c) => (
            <th key={c.id} scope="col">
              {SHORT[c.id] ?? c.id}
            </th>
          ))}
          <th scope="col">Evidence and next step</th>
        </tr>
      </thead>
      <tbody>
        {factors.map((f, i) => (
          <Fragment key={f.id}>
            {f.group !== factors[i - 1]?.group ? (
              <tr>
                <th scope="colgroup" colSpan={claims.length + 2}>
                  <span className="eyebrow">{f.group}</span>
                </th>
              </tr>
            ) : null}
            <tr>
              <th scope="row">
                {f.name}
                <span className="muted">{f.asks}</span>
              </th>
              {claims.map((c) => {
                const says = SAYS[f.status[c.id] ?? "NONE"];
                return (
                  <td key={c.id}>
                    <StatusBadge tone={says.tone}>{says.label}</StatusBadge>
                  </td>
                );
              })}
              <td>
                <div className="stack" style={{ gap: 4 }}>
                  {f.evidence.map((e) => (
                    <span key={e.text}>{e.text}</span>
                  ))}
                  {f.next ? (
                    <span className="muted">
                      Next: {f.next.capability ? <Link to={stepHref(f.next.capability, reportPath)}>{f.next.text}</Link> : f.next.text}
                    </span>
                  ) : null}
                </div>
              </td>
            </tr>
          </Fragment>
        ))}
      </tbody>
    </table>
  );
}

/** What a table comes to: its reading, the statements with their results, and the evidence by factor. */
export function CredibilityView({ table, reportPath }: { table: CredibilityTableDoc; reportPath: string | undefined }) {
  return (
    <>
      <p style={{ margin: 0 }}>{table.reading}</p>
      <ul className="stack" style={{ gap: 4, margin: 0, padding: 0, listStyle: "none" }} aria-label="Statements">
        {table.claims.map((c) => {
          const result = RESULT[c.result] ?? { label: c.result, tone: "neutral" as const };
          return (
            <li key={c.id} className="row" style={{ gap: 8 }}>
              <StatusBadge tone={result.tone}>{result.label}</StatusBadge>
              <span style={{ flex: 1, minWidth: 240 }}>{c.text}</span>
            </li>
          );
        })}
      </ul>
      <details>
        <summary>
          Evidence for each of the {table.factors.length} credibility factors of {table.standard}
        </summary>
        <Factors table={table} reportPath={reportPath} />
      </details>
      <span className="muted">{table.scope}</span>
    </>
  );
}

/** The table that a run of its own capability made, for the page of that run. */
export function CredibilityResult({ env }: { env: Envelope }) {
  if (env.capability !== CREDIBILITY_TABLE || !env.ok || env.dry_run || !env.result) return null;
  const { credibility_table: table, report_path } = env.result as unknown as {
    credibility_table: CredibilityTableDoc;
    report_path: string;
  };
  return <CredibilityView table={table} reportPath={report_path} />;
}

/**
 * Which evidence of the project answers which question of ASME V&V 40, for the check on the screen. It shows the
 * passport as it is kept, and brings it up to date with what was done since: more solves, a test, a sign-off.
 */
export function CredibilityTable({ check }: { check: PartCheckDoc }) {
  const qc = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const path = check.passport_path;
  const kept = useQuery({
    queryKey: ["credibility", path, check.receipt_sha256],
    queryFn: () => api.artifactJson<Record<string, unknown>>(path as string),
    enabled: path !== undefined,
    retry: false,
  });
  if (!check.credibility_passport || kept.isLoading) return null;

  // An earlier check keeps the table it was made with. Its folder may hold a later check by now.
  const current = isAbout(tableIn(kept.data), check);
  const passport = current && kept.data ? kept.data : check.credibility_passport;
  const table = tableIn(passport);
  // A report from before there was a table can still get one.
  const update = async () => {
    setBusy(true);
    setError(null);
    try {
      const env = await api.invoke(
        CREDIBILITY_TABLE,
        { workspace_dir: check.workspace_dir, report_path: check.report_path },
        false,
      );
      if (!env.ok) setError(env.error_message ?? "The table could not be made.");
      refreshProjectViews(qc);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const canUpdate = check.workspace_dir !== undefined && check.report_path !== undefined && (current || table === null);
  return (
    <section className="stack" style={{ gap: 6 }} aria-label="How credible the result is">
      <h4 style={{ margin: 0 }}>How credible this result is</h4>
      {table ? (
        <CredibilityView table={table} reportPath={check.report_path} />
      ) : (
        <p className="muted" style={{ margin: 0 }}>
          This check was made before its evidence was sorted by the credibility factors of ASME V&amp;V 40.
        </p>
      )}
      <div className="row">
        {canUpdate ? (
          <Button variant="secondary" disabled={busy} onClick={() => void update()}>
            {table ? "Update with the latest evidence" : "Sort the evidence"}
          </Button>
        ) : null}
        {current && path ? (
          <Button variant="tertiary" onClick={() => void api.downloadArtifact(path.replace(/\.json$/, ".html"))}>
            Download as a page
          </Button>
        ) : null}
        <Button
          variant="tertiary"
          onClick={() => downloadJson(`credibility-passport-${String(passport.passport_sha256).slice(0, 12)}.json`, passport)}
        >
          Download passport
        </Button>
        {busy ? <Spinner label="Reading the evidence" /> : null}
      </div>
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
    </section>
  );
}
