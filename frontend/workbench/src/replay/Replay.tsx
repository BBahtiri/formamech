/**
 * The bracket study, load by load, from saved results: no server and no solver.
 * It is built from the parts of the Workbench, so it looks and reads like it.
 */
import { useMemo, useState } from "react";
import { BY, Limits } from "../components/PartAnswers";
import Viewer3D from "../components/Viewer3D";
import { Button, Card, Stat, StatusBadge } from "../kit";
import { linearScale, niceTicks } from "../lib/chartMath";
import { useMode } from "../lib/mode";
import { percent } from "../lib/partLoads";
import { formatNumber } from "../lib/run";
import {
  QUANTITIES,
  answered,
  bend,
  gap,
  insideEveryBand,
  summary,
  type Numbers,
  type OtherKind,
  type Picture,
  type Places,
  type ReplayData,
  type ReplayLoad,
  type Summary,
} from "./data";

const REPO = "https://github.com/BBahtiri/formamech";

/** A kind of change, in the words of someone who makes it. */
const CHANGES: Record<string, string> = {
  other_support: "Support moved",
  pushed_back: "Force reversed",
  larger: "Larger load",
  smaller: "Smaller load",
  turned_further: "Force turned further",
  other_loaded_face: "Force on another face",
  other_material: "Another material",
  other_proportions: "Other proportions",
  other_mesh: "Finer mesh",
};

const spoken = (s: number) => (s < 0.1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(1)} s`);

/**
 * The surface with stress fields on it, in the form the Workbench viewer draws. The viewer
 * gets the part already bent, at its real size, so that it frames what is there to see.
 */
function Part3D({
  data,
  picture,
  places,
  names,
  shape,
}: {
  data: ReplayData;
  picture: Picture;
  places: Places;
  /** Name of the stress field of each state in the picture. */
  names: string[];
  /** The state whose movement bends the part. */
  shape: number;
}) {
  const { surface } = data;
  const key = names.join();
  const drawn = useMemo(
    () => bend(surface, picture, places, names, shape),
    // `names` is a new array on every draw of the page.
    [surface, picture, places, key, shape],
  );
  return (
    <div className="stack" style={{ gap: 4 }}>
      <Viewer3D mesh={drawn.mesh} fieldSet={drawn.fieldSet} height={340} opensWith={names[0] ?? ""} marks={drawn.marks} />
      <span className="muted">
        1 is where the part is held, 2 is where it is pushed. It is drawn bent as far as it really bends. Drag to turn.
      </span>
    </div>
  );
}

function Picker({
  data,
  chosen,
  shown,
  onChoose,
}: {
  data: ReplayData;
  chosen: number;
  shown: number[];
  onChoose: (i: number) => void;
}) {
  const W = 420;
  const H = 320;
  const M = { l: 40, r: 10, t: 10, b: 36 };
  const xMax = Math.max(...data.loads.map((l) => l.force_n)) * 1.04;
  const yMax = Math.max(...data.loads.map((l) => l.turned_deg)) * 1.06;
  const x = linearScale([0, xMax], [M.l, W - M.r]);
  const y = linearScale([0, yMax], [H - M.b, M.t]);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="replay-picker"
      role="group"
      aria-label="The 200 loads by force and direction. Choose one to see it."
    >
      {niceTicks(0, xMax, 5).map((t) => (
        <g key={`x${t}`}>
          <line x1={x(t)} x2={x(t)} y1={M.t} y2={H - M.b} className="replay-rule" />
          <text x={x(t)} y={H - M.b + 14} textAnchor="middle">
            {t}
          </text>
        </g>
      ))}
      {niceTicks(0, yMax, 5).map((t) => (
        <g key={`y${t}`}>
          <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} className="replay-rule" />
          <text x={M.l - 6} y={y(t) + 4} textAnchor="end">
            {t}°
          </text>
        </g>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle">
        Force on the part (N)
      </text>
      {shown.map((i) => {
        const load = data.loads[i] as ReplayLoad;
        const kind = answered(load) ? "model" : "solver";
        const missed = answered(load) && !insideEveryBand(load, data);
        return (
          <circle
            key={i}
            data-testid={`load-${i}`}
            cx={x(load.force_n)}
            cy={y(load.turned_deg)}
            r={i === chosen ? 7 : 4}
            className={`replay-dot replay-dot-${kind}${missed ? " replay-dot-missed" : ""}${
              i === chosen ? " replay-dot-chosen" : ""
            }`}
            onClick={() => onChoose(i)}
          >
            <title>{`Load ${i + 1}: ${formatNumber(load.force_n)} N`}</title>
          </circle>
        );
      })}
    </svg>
  );
}

function Comparison({ load, data }: { load: ReplayLoad; data: ReplayData }) {
  const given = answered(load);
  return (
    <div className="replay-scroll">
      <table className="table" aria-label="The model and FEM on this load">
        <thead>
          <tr>
            <th>Result</th>
            <th>{given ? "Model's answer" : "Model, not handed out"}</th>
            <th>FEM</th>
            <th className="replay-apart">Apart</th>
            <th>Band</th>
          </tr>
        </thead>
        <tbody>
          {QUANTITIES.map(([q, label, unit]) => {
            const band = data.bands.quantities[q];
            const apart = gap(load, q);
            return (
              <tr key={q}>
                <td>{label}</td>
                <td className="mono">
                  {formatNumber(load.model[q])} {unit}
                </td>
                <td className="mono">
                  {formatNumber(load.fem[q])} {unit}
                </td>
                <td className="mono replay-apart">{percent(apart)}</td>
                <td className="mono">
                  ± {percent(band)}{" "}
                  <span className={apart <= band ? "replay-inside" : "replay-outside"}>
                    {apart <= band ? "inside" : "outside"}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const FILTERS = [
  ["all", "All", (_: ReplayLoad, __: ReplayData) => true],
  ["model", "Answered", (l: ReplayLoad) => answered(l)],
  ["solver", "Sent to the solver", (l: ReplayLoad) => !answered(l)],
  ["missed", "Answered, but outside a band", (l: ReplayLoad, d: ReplayData) => answered(l) && !insideEveryBand(l, d)],
] as const;

function Loads({ data }: { data: ReplayData }) {
  const [chosen, setChosen] = useState(0);
  const [filter, setFilter] = useState<string>("all");
  const keep = FILTERS.find(([id]) => id === filter)?.[2] ?? FILTERS[0][2];
  const shown = data.loads.flatMap((l, i) => (keep(l, data) ? [i] : []));
  const load = data.loads[chosen] as ReplayLoad;
  const given = answered(load);
  const by = given ? BY.model : BY.solver;
  const step = (by: number) => {
    const at = shown.indexOf(chosen);
    const next = shown[(at < 0 ? 0 : at + by + shown.length) % shown.length];
    if (next !== undefined) setChosen(next);
  };
  return (
    <section aria-labelledby="loads" className="stack">
      <h2 id="loads">Pick any of the {data.loads.length} loads</h2>
      <div className="row" role="group" aria-label="Which loads to show">
        {FILTERS.map(([id, label, test]) => (
          <button
            key={id}
            type="button"
            className={`chip${filter === id ? " chip-active" : ""}`}
            aria-pressed={filter === id}
            onClick={() => {
              setFilter(id);
              const first = data.loads.findIndex((l) => test(l, data));
              if (first >= 0) setChosen(first);
            }}
          >
            {label} ({data.loads.filter((l) => test(l, data)).length})
          </button>
        ))}
      </div>
      <div className="replay-split">
        <Card>
          <div className="stack" style={{ gap: 8 }}>
            <Picker data={data} chosen={chosen} shown={shown} onChoose={setChosen} />
            <span className="muted">
              Each dot is a load the model had not seen. Green was answered by the model, amber was sent to the solver.
              Height is how far the force is turned.
            </span>
            <div className="row">
              <Button onClick={() => step(-1)}>Previous load</Button>
              <Button onClick={() => step(1)}>Next load</Button>
            </div>
          </div>
        </Card>
        <Card>
          <div className="stack">
            <div className="row">
              <h3>Load {chosen + 1}</h3>
              <StatusBadge tone={given ? by.tone : "fallback"}>
                {given ? "answered by the model" : "sent to the solver"}
              </StatusBadge>
              <span className="muted">
                {formatNumber(load.force_n)} N, turned {formatNumber(load.turned_deg)}°
              </span>
            </div>
            <p>
              {given
                ? `The model passed its checks and answered in ${spoken(load.answer_s)}.`
                : `The model would not answer because ${load.doubts.join("; ")} (${(
                    load.out_of_balance / data.bands.out_of_balance
                  ).toFixed(1)} times the most seen). The solver answered in ${spoken(load.solve_s)}.`}
            </p>
            <Comparison load={load} data={data} />
            <Part3D
              data={data}
              picture={load.picture}
              places={data.surface}
              names={["model_stress_mpa", "fem_stress_mpa"]}
              shape={given ? 0 : 1}
            />
          </div>
        </Card>
      </div>
    </section>
  );
}

function FemNumbers({ fem }: { fem: Numbers }) {
  return (
    <div className="grid grid-3">
      {QUANTITIES.map(([q, label, unit]) => (
        <Stat key={q} label={`${label}, FEM`} value={`${formatNumber(fem[q])} ${unit}`} />
      ))}
    </div>
  );
}

function Changes({ data }: { data: ReplayData }) {
  const order = Object.keys(CHANGES);
  const kinds = [...data.others].sort((a, b) => order.indexOf(a.kind) - order.indexOf(b.kind));
  const [kind, setKind] = useState(kinds[0]?.kind ?? "");
  const chosen = kinds.find((o) => o.kind === kind) as OtherKind | undefined;
  if (!chosen) return null;
  // Reversing a load that was answered shows more than one that was drawn at random.
  const turnedRound = chosen.kind === "pushed_back";
  const one = turnedRound ? data.reversed : chosen;
  const { otherAsked, otherAnswered } = summary(data);
  return (
    <section aria-labelledby="changes" className="stack">
      <h2 id="changes">Change something else, and it stops answering</h2>
      <p className="muted">
        {otherAsked} more questions of kinds the model had not learned. It answered {otherAnswered} of them.
      </p>
      <div className="row" role="group" aria-label="What was changed">
        {kinds.map((o) => (
          <button
            key={o.kind}
            type="button"
            className={`chip${o.kind === kind ? " chip-active" : ""}`}
            aria-pressed={o.kind === kind}
            onClick={() => setKind(o.kind)}
          >
            {CHANGES[o.kind] ?? o.kind}: {o.answered_by_model} of {o.asked}
          </button>
        ))}
      </div>
      <Card>
        <div className="stack">
          <div className="row">
            <h3>{CHANGES[chosen.kind] ?? chosen.kind}</h3>
            <StatusBadge tone="fallback">sent to the solver</StatusBadge>
          </div>
          <p>
            {turnedRound ? `This is load ${data.reversed.of + 1}, which was answered, with its force reversed. ` : ""}
            The model would not answer because {one.doubts.join("; ")}. The solver answered in {spoken(one.solve_s)}.
          </p>
          <FemNumbers fem={one.fem} />
          {one.picture && one.places ? (
            <Part3D data={data} picture={one.picture} places={one.places} names={["fem_stress_mpa"]} shape={0} />
          ) : (
            <p className="muted">This part has another mesh, so only its numbers are shown.</p>
          )}
        </div>
      </Card>
    </section>
  );
}

function Cost({ data, of }: { data: ReplayData; of: Summary }) {
  const { setup } = data;
  return (
    <section aria-labelledby="cost" className="stack">
      <h2 id="cost">What it took</h2>
      <Card>
        <div className="stack">
          <div className="grid grid-4">
            <Stat label="FEM solves to teach the model" value={setup.training_solves + setup.training_check_solves} />
            <Stat label="FEM solves to measure the error bands" value={setup.calibration_solves} />
            <Stat label="FEM solves for declined loads" value={of.declined} />
            <Stat label={`FEM solves in all, for ${of.loads} loads`} value={of.solves} />
          </div>
          <p>
            On a part this small one solve takes about {spoken(of.solveSeconds)}, so the time saved here is small. An
            answer from the model takes about {spoken(of.answerSeconds)}. The setup pays off when one solve takes much
            longer, or when the same part gets many more loads.
          </p>
        </div>
      </Card>
    </section>
  );
}

export function Replay({ data }: { data: ReplayData }) {
  const [mode, toggle] = useMode();
  const of = summary(data);
  const { coverage, confidence } = data.bands;
  const { load_from, load_to, turn_deg } = data.family;
  return (
    <main className="replay stack">
      <header className="stack" style={{ gap: 12 }}>
        <div className="row spread">
          <div className="row">
            <a href={REPO} className="replay-brand">
              FormaMech
            </a>
            <StatusBadge tone="unverified">saved results, nothing is computed here</StatusBadge>
          </div>
          <Button variant="tertiary" onClick={toggle}>
            {mode === "dark" ? "Light" : "Dark"} mode
          </Button>
        </div>
        <h1>
          A model answered {of.answered} of {of.loads} new loads on a rubber bracket. It sent the other {of.declined} to
          the solver.
        </h1>
        <p className="muted">
          The model learned this one part from finite element (FEM) solves, then got loads it had not seen. Every load
          was also solved with FEM, so you can check each answer.
        </p>
        <div className="grid grid-3">
          <Stat
            label="answers inside every error band"
            value={`${of.answeredInside} of ${of.answered}`}
            hint={`bands of ${percent(Math.min(...Object.values(data.bands.quantities)))} to ${percent(
              Math.max(...Object.values(data.bands.quantities)),
            )}`}
          />
          <Stat
            label="declined loads that would have been inside anyway"
            value={`${of.declinedInside} of ${of.declined}`}
            hint="it could not show that, so it did not claim it"
          />
          <Stat
            label="changed questions answered"
            value={`${of.otherAnswered} of ${of.otherAsked}`}
            hint="moved support, reversed force and more"
          />
        </div>
      </header>

      <Loads data={data} />
      <Changes data={data} />
      <Cost data={data} of={of} />

      <section aria-labelledby="limits" className="stack">
        <h2 id="limits">What this does not show</h2>
        <Limits
          of={[
            "The model is compared with FEM on the same mesh. That says nothing about the mesh, the material model or a test in a lab.",
            `The bands are meant to hold for at least ${percent(coverage)} of loads in the learned range, each result taken by itself, with ${percent(
              confidence,
            )} confidence. They are not a promise for every single load.`,
            `The loads were drawn from the range that was learned: ${load_from} to ${load_to} times the part's load, turned up to ${turn_deg}° about two axes.`,
            `This is one small part with ${data.surface.mesh_nodes.toLocaleString("en-US")} nodes. Another part, mesh or material starts from nothing.`,
          ]}
        />
      </section>

      <footer className="stack muted" style={{ gap: 4 }}>
        <span>
          To record these results again: <code>python -m scripts.verify_part_answers --only rubber --replay
          docs/assets/validation/part_answers_replay.json</code>
        </span>
        <span>
          Solver and model code at revision <code>{data.revision.slice(0, 7)}</code>.{" "}
          <a href={`${REPO}/blob/main/docs/quick-answers.md`}>How to try other loads on your own part</a>
          {" · "}
          <a href={REPO}>Source code</a>
        </span>
      </footer>
    </main>
  );
}
