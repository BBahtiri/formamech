import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { ApiError, api } from "../api/client";
import type { Envelope } from "../api/types";
import { Button, Card, CostChip, Spinner, Stat, StatusBadge, type Tone } from "../kit";
import { linearScale, niceTicks } from "../lib/chartMath";
import {
  ADOPT_JUDGED_DESIGN,
  JUDGE_DESIGNS,
  TEACH_JUDGE,
  force,
  judgedDesigns,
  taughtJudge,
  type AdoptedDesign,
  type JudgedDesign,
  type JudgeBand,
  type JudgedDesigns as Ranking,
} from "../lib/judgedDesigns";
import { percent } from "../lib/partLoads";
import { useCapability } from "../lib/queries";
import type { FormPatch } from "../lib/robotSelection";
import { formatNumber } from "../lib/run";
import { useHashScroll } from "../lib/scroll";
import { CapabilityTool } from "./CapabilityTool";
import { DesignShape } from "./DesignShape";
import { JobCard } from "./JobCard";
import { LoadHistoryResult } from "./LoadHistoryResult";
import { Limits, Warnings } from "./PartAnswers";
import { XYChart } from "./XYChart";

const VERDICT: Record<JudgedDesign["carries_the_load"], { label: string; tone: Tone }> = {
  yes: { label: "carries it", tone: "certified" },
  no: { label: "breaks before", tone: "refused" },
  open: { label: "too close to tell", tone: "unverified" },
};
const FIRST = 10;

const signed = (share: number) => `${share < 0 ? "−" : "+"}${percent(Math.abs(share))}`;
const bandText = (band: JudgeBand) => `${signed(band.lower)} to ${signed(band.upper)}`;

const W = 720;
const H = 260;
const M = { l: 56, r: 12, t: 14, b: 38 };

/** Every judged design with its band, in the order of the ranking, against the load it has to carry. */
function RankedBands({ designs, needed }: { designs: JudgedDesign[]; needed: number }) {
  const shown = designs.flatMap((d) => (d.breaks_at_n ? [{ name: d.name, load: d.breaks_at_n }] : []));
  if (shown.length < 3) return null;
  const top = 1.05 * Math.max(needed, ...shown.map((d) => d.load.upper));
  const sx = linearScale([0.5, shown.length + 0.5], [M.l, W - M.r]);
  const sy = linearScale([0, top], [H - M.b, M.t]);
  // Where the line runs free of the bands: under the best designs, or over the last ones.
  const under = shown.slice(0, Math.ceil(shown.length / 4)).every((d) => d.load.lower > needed);
  const label = `Breaking load of ${shown.length} designs with its error band, against the ${force(needed)} they have to carry`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} style={{ width: "100%", maxWidth: W, height: "auto" }}>
      {niceTicks(0, top, 5).map((v) => (
        <g key={v}>
          <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke="var(--hairline)" />
          <text x={M.l - 8} y={sy(v) + 4} textAnchor="end" fontSize="12" fill="var(--ink-subtle)">
            {formatNumber(v / 1000)}
          </text>
        </g>
      ))}
      {shown.map((d, i) => (
        <g key={d.name}>
          <title>{`${i + 1}. ${d.name}: ${force(d.load.value)}, ${force(d.load.lower)} to ${force(d.load.upper)}`}</title>
          <line
            x1={sx(i + 1)}
            x2={sx(i + 1)}
            y1={sy(d.load.lower)}
            y2={sy(d.load.upper)}
            stroke="var(--ink-tertiary)"
            strokeWidth={Math.max(1, Math.min(6, (0.5 * (W - M.l - M.r)) / shown.length))}
          />
          <circle cx={sx(i + 1)} cy={sy(d.load.value)} r={shown.length > 80 ? 1.8 : 3} fill="var(--accent)" />
        </g>
      ))}
      <line x1={M.l} x2={W - M.r} y1={sy(needed)} y2={sy(needed)} stroke="var(--danger)" strokeDasharray="5 4" />
      <text
        x={under ? M.l + 4 : W - M.r}
        y={sy(needed) + (under ? 16 : -6)}
        textAnchor={under ? "start" : "end"}
        fontSize="12"
        fill="var(--ink)"
      >
        has to carry {force(needed)}
      </text>
      <text x={(M.l + W - M.r) / 2} y={H - 8} textAnchor="middle" fontSize="12" fill="var(--ink-subtle)">
        Designs, best first
      </text>
      <text
        x={14}
        y={(M.t + H - M.b) / 2}
        textAnchor="middle"
        fontSize="12"
        fill="var(--ink-subtle)"
        transform={`rotate(-90 14 ${(M.t + H - M.b) / 2})`}
      >
        Breaks at (kN)
      </text>
    </svg>
  );
}

/** From an estimate to a solve: the design becomes a part, then the solver breaks it. */
function Confirm({ design, workspace }: { design: JudgedDesign; workspace: string }) {
  const [meshJob, setMeshJob] = useState<string | null>(null);
  const [breakJob, setBreakJob] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const qc = useQueryClient();
  const { data: solver } = useCapability("multiphysics.solve_phase_field_fracture_3d");

  const start = async (capability: string, args: Record<string, unknown>, keep: (id: string) => void) => {
    setBusy(true);
    setError(null);
    try {
      keep((await api.submitJob(capability, args, false)).id);
      await qc.invalidateQueries({ queryKey: ["jobs"] });
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="stack">
      {meshJob === null ? (
        <div className="row">
          <Button
            variant="secondary"
            disabled={busy}
            onClick={() => void start(ADOPT_JUDGED_DESIGN, { workspace_dir: workspace, design: design.name }, setMeshJob)}
          >
            Make it a part
          </Button>
          <span className="muted">
            Meshes {design.name} in a folder of its own, held and loaded at the holes the judge knows.
          </span>
        </div>
      ) : (
        <JobCard
          jobId={meshJob}
          renderResult={(env: Envelope) => {
            const part = env.ok ? (env.result as unknown as AdoptedDesign | null) : null;
            if (!part?.break_with) return null;
            return (
              <div className="stack">
                <p style={{ margin: 0 }}>{part.note}</p>
                <div className="row">
                  <Button
                    variant="primary"
                    disabled={busy || breakJob !== null}
                    onClick={() => void start(part.break_with.capability, part.break_with.arguments, setBreakJob)}
                  >
                    Break it with the solver
                  </Button>
                  {solver ? <CostChip cost={solver.cost_class} /> : null}
                </div>
              </div>
            );
          }}
        />
      )}
      {error ? (
        <div className="banner banner-danger" role="alert">
          {error}
        </div>
      ) : null}
      {breakJob ? <JobCard jobId={breakJob} renderResult={(env) => <LoadHistoryResult env={env} />} /> : null}
    </div>
  );
}

/** A ranking of designs by the load at which they break, best first. */
export function JudgedDesignsResult({ result }: { result: unknown }) {
  const doc = judgedDesigns(result);
  const [all, setAll] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  if (!doc) return null;
  const { counts, needed_load_n: needed } = doc;
  const { band } = doc.judge;
  const known = doc.designs.filter((d) => d.breaks_at_n !== null);
  const strangers = doc.designs.filter((d) => d.breaks_at_n === null);
  const chosen = known.find((d) => d.name === open);
  return (
    <Card>
      <div className="stack">
        <div className="row">
          <StatusBadge tone={known.length ? "certified" : "refused"}>
            {known.length ? "within the error band" : "not answered"}
          </StatusBadge>
          <span className="muted">
            {known.length} of {doc.designs.length} judged in {Number(doc.seconds.toPrecision(2))} s, as {doc.judge.family}
          </span>
        </div>
        <p style={{ margin: 0 }}>{doc.meaning}</p>
        <Warnings of={doc.warnings} />
        {known.length ? <Numbers doc={doc} /> : null}
        <RankedBands designs={known} needed={needed} />
        {known.length ? (
          <div style={{ overflowX: "auto" }}>
            <table className="table" aria-label="Designs ranked by the load at which they break">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Design</th>
                  <th>Breaks at</th>
                  <th title={`For ${percent(band.coverage)} of designs`}>Error band</th>
                  <th>{force(needed)}</th>
                  <th>Volume (cm³)</th>
                  <th>Starts near (mm)</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {known.slice(0, all ? known.length : FIRST).map((d, i) => {
                  const said = VERDICT[d.carries_the_load];
                  const load = d.breaks_at_n!;
                  return (
                    <tr key={d.name}>
                      <td>{i + 1}</td>
                      <td>{d.name}</td>
                      <td className="mono" style={{ whiteSpace: "nowrap" }}>
                        {force(load.value)}
                      </td>
                      <td className="mono" style={{ whiteSpace: "nowrap" }}>
                        {force(load.lower)} to {force(load.upper)}
                      </td>
                      <td>
                        <StatusBadge tone={said.tone}>{said.label}</StatusBadge>
                      </td>
                      <td className="mono">{d.volume_cm3 === null ? null : formatNumber(d.volume_cm3)}</td>
                      <td className="mono">{d.starts_near_mm[0]?.map((v) => v.toFixed(0)).join(", ")}</td>
                      <td>
                        {d.view || d.file ? (
                          <Button
                            variant="tertiary"
                            aria-expanded={open === d.name}
                            aria-label={`${open === d.name ? "Close" : "Look closer at"} ${d.name}`}
                            onClick={() => setOpen(open === d.name ? null : d.name)}
                          >
                            {open === d.name ? "Close" : "Look closer"}
                          </Button>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : null}
        {known.length > FIRST ? (
          <div>
            <Button variant="tertiary" onClick={() => setAll(!all)}>
              {all ? `Show the first ${FIRST}` : `Show all ${known.length}`}
            </Button>
          </div>
        ) : null}
        {chosen ? (
          <div className="stack" key={chosen.name}>
            {chosen.view ? <DesignShape design={chosen} file={chosen.view} version={doc.judge.sha256} /> : null}
            {chosen.file ? <Confirm design={chosen} workspace={doc.workspace_dir} /> : null}
          </div>
        ) : null}
        {strangers.length ? (
          <details open={!known.length}>
            <summary>{counts.unknown} not judged</summary>
            <ul className="stack" style={{ gap: 2, paddingLeft: 18 }}>
              {strangers.slice(0, 50).map((d) => (
                <li key={d.name}>
                  {d.name}: {d.doubts.join("; ")}.
                </li>
              ))}
            </ul>
          </details>
        ) : null}
        <Limits of={doc.limits} />
      </div>
    </Card>
  );
}

function Numbers({ doc }: { doc: Ranking }) {
  const { counts } = doc;
  const { band } = doc.judge;
  return (
    <div className="grid grid-4">
      <Stat label={`Carry ${force(doc.needed_load_n)}`} value={counts.carry} hint="with their whole error band" />
      <Stat label="Break before" value={counts.break} hint="with their whole error band" />
      <Stat label="Too close to tell" value={counts.open} hint="confirm these with the solver" />
      <Stat
        label="Error band"
        value={bandText(band)}
        hint={`for ${percent(band.coverage)} of designs, from ${band.designs} that the solver broke`}
      />
    </div>
  );
}

/** How the judge did on the designs that it had not seen and the solver broke. */
export function TaughtJudgeResult({ result }: { result: unknown }) {
  const doc = taughtJudge(result);
  if (!doc) return null;
  const { band } = doc.judge;
  const kilo = (row: { solver_n: number; judge_n: number }) => [row.solver_n / 1000, row.judge_n / 1000] as const;
  const tested = [...doc.tested].sort((a, b) => a.solver_n - b.solver_n).map(kilo);
  const ends = [tested[0]?.[0] ?? 0, tested[tested.length - 1]?.[0] ?? 0];
  return (
    <Card>
      <div className="stack">
        <p style={{ margin: 0 }}>{doc.meaning}</p>
        <Warnings of={doc.warnings} />
        <div className="grid grid-3">
          <Stat label="Error in the middle" value={percent(band.median_error)} hint="of the breaking load, against the solver" />
          <Stat
            label="Error band"
            value={bandText(band)}
            hint={`for ${percent(band.coverage)} of designs, from ${band.designs} that the solver broke`}
          />
          <Stat label="Break where the judge said" value={percent(band.one_place_right)} hint="within 10 mm of one of its three places" />
        </div>
        <XYChart
          series={[
            { label: "Designs the judge had not seen", x: tested.map((t) => t[0]), y: tested.map((t) => t[1]), color: "var(--accent)", markers: true },
            { label: "Judge and solver agree", x: ends, y: ends, color: "var(--ink-tertiary)", dashed: true },
          ]}
          xLabel="Solver breaks it at (kN)"
          yLabel="Judge says (kN)"
          ariaLabel="Breaking load by the judge against that of the solver"
        />
        {doc.left_out.length ? (
          <details>
            <summary>{doc.left_out.length} left out</summary>
            <ul className="stack" style={{ gap: 2, paddingLeft: 18 }}>
              {doc.left_out.slice(0, 50).map((d) => (
                <li key={d.name}>
                  {d.name}: {d.because}.
                </li>
              ))}
            </ul>
          </details>
        ) : null}
        <Limits of={doc.limits} />
      </div>
    </Card>
  );
}

/** Uploads STL files and adds them to the designs of a form. */
function AddDesigns({ onAdded }: { onAdded: (patch: (last: FormPatch | null) => FormPatch) => void }) {
  const qc = useQueryClient();
  const picker = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const add = async (files: FileList | null) => {
    if (!files?.length) return;
    setBusy(true);
    setError(null);
    const paths: string[] = [];
    try {
      for (const file of files) paths.push((await api.upload(file)).path);
    } catch (e) {
      setError(e instanceof ApiError ? `${e.code}: ${e.message}` : String(e));
    } finally {
      setBusy(false);
    }
    if (!paths.length) return;
    await qc.invalidateQueries({ queryKey: ["files"] });
    onAdded((last) => ({
      version: (last?.version ?? 0) + 1,
      apply: (form) => ({
        ...form,
        designs: [...new Set([...((form["designs"] as string[] | undefined) ?? []).filter(Boolean), ...paths])],
      }),
    }));
  };
  return (
    <span className="stack" style={{ gap: 8 }}>
      <span className="row">
        <input
          ref={picker}
          type="file"
          accept=".stl"
          multiple
          hidden
          aria-label="STL files of the designs"
          onChange={(e) => void add(e.target.files)}
        />
        <Button variant="tertiary" disabled={busy} onClick={() => picker.current?.click()}>
          Add STL files
        </Button>
        {busy ? <Spinner label="Adding designs" /> : <span className="muted">Or name a folder of the project.</span>}
      </span>
      {error ? (
        <span className="banner banner-danger" role="alert">
          {error}
        </span>
      ) : null}
    </span>
  );
}

/** Rank a folder of designs of a brittle part by the load at which they break. */
export function JudgeDesigns() {
  const { data: cap } = useCapability(JUDGE_DESIGNS);
  const [ranked, setRanked] = useState<FormPatch | null>(null);
  const [taught, setTaught] = useState<FormPatch | null>(null);
  useHashScroll("judge-designs", cap !== undefined);
  return (
    <div id="judge-designs" className="stack">
      <CapabilityTool
        capability={JUDGE_DESIGNS}
        title="Rank your designs by the load that breaks them"
        intro={
          <div className="stack" style={{ gap: 8 }}>
            <span>
              For many designs of one brittle part that are held and loaded at the same holes, such as the results of a
              topology optimisation. A neural operator reads each shape and says where it breaks and at which load, with
              an error band. The solver then confirms the ones you choose, and looks for the crack where the operator
              expects it. It needs a judge that was taught on designs of this kind.
            </span>
            <AddDesigns onAdded={setRanked} />
          </div>
        }
        runLabel="Rank the designs"
        view={(result) => <JudgedDesignsResult result={result} />}
        patches={[ranked]}
      />
      <details>
        <summary>Teach a judge for your part</summary>
        <div style={{ marginTop: 12 }}>
          <CapabilityTool
            capability={TEACH_JUDGE}
            title="Teach a judge for your part"
            intro={
              <div className="stack" style={{ gap: 8 }}>
                <span>
                  The part of the project says how the designs are held and loaded, and of what material they are. Each
                  design is solved once, the operator learns the stress in them, and the solver breaks some that it has
                  not seen, which gives the error band. That takes about a minute for each design and some minutes for
                  each one to break. A run that reaches its time limit keeps what is done: start it again, and it goes
                  on. A dry run says what is left to do.
                </span>
                <AddDesigns onAdded={setTaught} />
              </div>
            }
            runLabel="Teach the judge"
            view={(result) => <TaughtJudgeResult result={result} />}
            patches={[taught]}
          />
        </div>
      </details>
    </div>
  );
}
